# Copyright 2023 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Sampler: draws equation program skeletons from an LLM.

Changes over the original LLM-SR sampler
-----------------------------------------
* Multi-provider support via ``LocalLLM._draw_samples_api``:
    - openai    → OpenAI SDK  (o3, o4-mini, gpt-4o, …)
    - anthropic → Anthropic SDK (claude-opus-4-5, claude-sonnet-4-5, …)
    - google    → Google Generative AI SDK (gemini-2.5-pro, …)
    - deepseek  → OpenAI-compatible SDK pointed at DeepSeek's endpoint
* Reasoning-model awareness: temperature is omitted for o-series and
  deepseek-reasoner (those models set it internally).
* ``_extract_body`` unchanged – works for all providers.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Collection, Sequence, Type

import numpy as np
import requests

from llmsr import buffer
from llmsr import config as config_lib
from llmsr import evaluator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Models that do NOT accept an explicit temperature parameter
# ---------------------------------------------------------------------------
_NO_TEMPERATURE_MODELS: set[str] = {
    "o1", "o1-mini", "o1-preview",
    "o3", "o3-mini",
    "o4-mini",
    "deepseek-reasoner",
}

_INSTRUCTION_PROMPT = (
    "You are a helpful assistant tasked with discovering mathematical function "
    "structures for scientific systems. "
    "Complete the 'equation' function below, considering the physical meaning "
    "and relationships of inputs.\n\n"
)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class LLM(ABC):
    def __init__(self, samples_per_prompt: int) -> None:
        self._samples_per_prompt = samples_per_prompt

    def _draw_sample(self, prompt: str) -> str:
        raise NotImplementedError("Must provide a language model.")

    @abstractmethod
    def draw_samples(self, prompt: str, config: config_lib.Config) -> Collection[str]:
        return [self._draw_sample(prompt) for _ in range(self._samples_per_prompt)]


# ---------------------------------------------------------------------------
# Sampler orchestrator (unchanged logic, compatible with new LLM subclass)
# ---------------------------------------------------------------------------

class Sampler:
    """Continuously gets prompts, samples programs, sends them for analysis."""

    _global_samples_nums: int = 1

    def __init__(
        self,
        database: buffer.ExperienceBuffer,
        evaluators: Sequence[evaluator.Evaluator],
        samples_per_prompt: int,
        config: config_lib.Config,
        max_sample_nums: int | None = None,
        llm_class: Type[LLM] = LLM,
    ) -> None:
        self._samples_per_prompt = samples_per_prompt
        self._database = database
        self._evaluators = evaluators
        self._llm = llm_class(samples_per_prompt)
        self._max_sample_nums = max_sample_nums
        self.config = config

    def sample(self, **kwargs) -> None:
        while True:
            if (
                self._max_sample_nums
                and self.__class__._global_samples_nums >= self._max_sample_nums
            ):
                break

            prompt = self._database.get_prompt()
            t0 = time.time()
            samples = self._llm.draw_samples(prompt.code, self.config)
            sample_time = (time.time() - t0) / self._samples_per_prompt

            for sample in samples:
                self._global_sample_nums_plus_one()
                cur = self._get_global_sample_nums()
                chosen: evaluator.Evaluator = np.random.choice(self._evaluators)
                chosen.analyse(
                    sample,
                    prompt.island_id,
                    prompt.version_generated,
                    **kwargs,
                    global_sample_nums=cur,
                    sample_time=sample_time,
                )

    def _get_global_sample_nums(self) -> int:
        return self.__class__._global_samples_nums

    def set_global_sample_nums(self, num: int) -> None:
        self.__class__._global_samples_nums = num

    def _global_sample_nums_plus_one(self) -> None:
        self.__class__._global_samples_nums += 1


# ---------------------------------------------------------------------------
# Body extraction (provider-agnostic)
# ---------------------------------------------------------------------------

def _extract_body(sample: str, config: config_lib.Config) -> str:
    """Strip everything before (and including) the function signature."""
    lines = sample.splitlines()
    func_body_lineno = 0
    found = False
    for lineno, line in enumerate(lines):
        if line[:3] == "def":
            func_body_lineno = lineno
            found = True
            break

    if not found:
        return sample

    if config.use_api:
        # API models generally produce correct indentation
        return "\n".join(lines[func_body_lineno + 1:]) + "\n"
    else:
        # Local Mixtral-style models sometimes produce unindented lines
        code = ""
        indent = "    "
        for line in lines[func_body_lineno + 1:]:
            if line[:4] != indent:
                line = indent + line
            code += line + "\n"
        return code


# ---------------------------------------------------------------------------
# Provider-specific helpers
# ---------------------------------------------------------------------------

def _call_openai(
    prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
    api_key: str,
) -> str:
    """Call the OpenAI Chat Completions API (also used for DeepSeek)."""
    try:
        from openai import OpenAI  # pip install openai>=1.0
    except ImportError as exc:
        raise ImportError("Install openai>=1.0: pip install openai") from exc

    client = OpenAI(api_key=api_key)
    kwargs: dict = dict(model=model, messages=[{"role": "user", "content": prompt}],
                        max_tokens=max_tokens)
    if model not in _NO_TEMPERATURE_MODELS:
        kwargs["temperature"] = temperature

    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


def _call_deepseek(
    prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
    api_key: str,
) -> str:
    """Call DeepSeek via its OpenAI-compatible endpoint."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("Install openai>=1.0: pip install openai") from exc

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    kwargs: dict = dict(model=model, messages=[{"role": "user", "content": prompt}],
                        max_tokens=max_tokens)
    if model not in _NO_TEMPERATURE_MODELS:
        kwargs["temperature"] = temperature

    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


def _call_anthropic(
    prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
    api_key: str,
) -> str:
    """Call Anthropic Claude via the official SDK."""
    try:
        import anthropic  # pip install anthropic
    except ImportError as exc:
        raise ImportError("Install anthropic: pip install anthropic") from exc

    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text if msg.content else ""


def _call_google(
    prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
    api_key: str,
) -> str:
    """Call Google Gemini via the generativeai SDK."""
    try:
        import google.generativeai as genai  # pip install google-generativeai
    except ImportError as exc:
        raise ImportError(
            "Install google-generativeai: pip install google-generativeai"
        ) from exc

    genai.configure(api_key=api_key)
    gen_model = genai.GenerativeModel(model)
    gen_cfg = genai.GenerationConfig(temperature=temperature, max_output_tokens=max_tokens)
    response = gen_model.generate_content(prompt, generation_config=gen_cfg)
    return response.text or ""


# ---------------------------------------------------------------------------
# Dispatch table
# ---------------------------------------------------------------------------

_PROVIDER_ENV_KEYS: dict[str, str] = {
    "openai":    "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google":    "GOOGLE_API_KEY",
    "deepseek":  "DEEPSEEK_API_KEY",
}

_PROVIDER_CALLERS = {
    "openai":    _call_openai,
    "anthropic": _call_anthropic,
    "google":    _call_google,
    "deepseek":  _call_deepseek,
}


# ---------------------------------------------------------------------------
# Concrete LLM class
# ---------------------------------------------------------------------------

class LocalLLM(LLM):
    """LLM wrapper that supports local HF server *and* remote API providers."""

    def __init__(self, samples_per_prompt: int, batch_inference: bool = True,
                 trim: bool = True) -> None:
        super().__init__(samples_per_prompt)
        self._batch_inference = batch_inference
        self._trim = trim
        self._local_url = "http://127.0.0.1:5000/completions"

    # ------------------------------------------------------------------ #
    #  Top-level dispatch                                                  #
    # ------------------------------------------------------------------ #

    def draw_samples(self, prompt: str, config: config_lib.Config) -> Collection[str]:
        full_prompt = "\n".join([_INSTRUCTION_PROMPT, prompt])
        if config.use_api:
            return self._draw_samples_api(full_prompt, config)
        return self._draw_samples_local(full_prompt, config)

    # ------------------------------------------------------------------ #
    #  Local (HuggingFace) server path                                    #
    # ------------------------------------------------------------------ #

    def _draw_samples_local(self, prompt: str, config: config_lib.Config) -> list[str]:
        while True:
            try:
                all_samples: list[str] = []
                if self._batch_inference:
                    response = self._do_local_request(prompt)
                    all_samples.extend(response)
                else:
                    for _ in range(self._samples_per_prompt):
                        all_samples.append(self._do_local_request(prompt)[0])
                if self._trim:
                    all_samples = [_extract_body(s, config) for s in all_samples]
                return all_samples
            except Exception as exc:
                logger.debug("Local LLM request failed (%s), retrying…", exc)

    def _do_local_request(self, content: str) -> list[str]:
        content = content.strip()
        repeat = self._samples_per_prompt if self._batch_inference else 1
        payload = {
            "prompt": content,
            "repeat_prompt": repeat,
            "params": {
                "do_sample": True,
                "temperature": None,
                "top_k": None,
                "top_p": None,
                "add_special_tokens": False,
                "skip_special_tokens": True,
            },
        }
        resp = requests.post(
            self._local_url,
            data=json.dumps(payload),
            headers={"Content-Type": "application/json"},
            timeout=120,
        )
        resp.raise_for_status()
        content_out = resp.json()["content"]
        return content_out if isinstance(content_out, list) else [content_out]

    # ------------------------------------------------------------------ #
    #  Remote API path (multi-provider)                                   #
    # ------------------------------------------------------------------ #

    def _draw_samples_api(self, prompt: str, config: config_lib.Config) -> list[str]:
        provider = config.api_provider.lower()
        model    = config.api_model
        temperature = config.api_temperature
        max_tokens  = config.api_max_tokens

        if provider not in _PROVIDER_CALLERS:
            raise ValueError(
                f"Unknown api_provider '{provider}'. "
                f"Choose from: {list(_PROVIDER_CALLERS.keys())}"
            )

        env_key = _PROVIDER_ENV_KEYS[provider]
        api_key = os.environ.get(env_key, "")
        if not api_key:
            raise EnvironmentError(
                f"API key not set. Export {env_key} before running."
            )

        caller = _PROVIDER_CALLERS[provider]
        all_samples: list[str] = []

        for _ in range(self._samples_per_prompt):
            while True:
                try:
                    response = caller(prompt, model, temperature, max_tokens, api_key)
                    if self._trim:
                        response = _extract_body(response, config)
                    all_samples.append(response)
                    break
                except Exception as exc:
                    logger.warning(
                        "[%s/%s] API call failed: %s – retrying…", provider, model, exc
                    )

        return all_samples