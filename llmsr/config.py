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

"""Configuration for LLM-SR experiments.

Additions over original:
  - api_provider  : which LLM provider to use ('openai' | 'anthropic' | 'google' | 'deepseek')
  - api_model     : model name (see RECOMMENDED_MATH_MODELS for best options per provider)
  - compute_ned   : whether to compute Normalized Edit Distance at the end
  - ground_truth_eq: sympy-parseable ground-truth equation string for NED computation

Best math-focused GenAI models (as of 2025-2026):
  openai     → "o3", "o4-mini"                (OpenAI reasoning series)
  anthropic  → "claude-opus-4-5", "claude-sonnet-4-5"
  google     → "gemini-2.5-pro", "gemini-2.5-flash"
  deepseek   → "deepseek-reasoner"            (DeepSeek-R1 via API)
"""
from __future__ import annotations

import dataclasses
from typing import Type, Optional
import os

from llmsr import sampler
from llmsr import evaluator


@dataclasses.dataclass(frozen=True)
class ExperienceBufferConfig:
    """Configures Experience Buffer parameters.
    
    Args:
        functions_per_prompt (int): Number of previous hypotheses to include in prompts
        num_islands (int): Number of islands in experience buffer for diversity
        reset_period (int): Seconds between weakest island resets
        cluster_sampling_temperature_init (float): Initial cluster softmax sampling temperature
        cluster_sampling_temperature_period (int): Period for temperature decay
    """
    functions_per_prompt: int = 2 
    num_islands: int = 10 
    reset_period: int = 4 * 60 * 60
    cluster_sampling_temperature_init: float = 0.1
    cluster_sampling_temperature_period: int = 30_000


@dataclasses.dataclass(frozen=True)
class Config:
    """Master configuration for an LLM-SR run.

    Args:
        experience_buffer: Evolution multi-population settings.
        num_samplers (int): Parallel sampler threads.
        num_evaluators (int): Parallel evaluator threads.
        samples_per_prompt (int): Hypothesis candidates per prompt.
        evaluate_timeout_seconds (int): Per-hypothesis evaluation timeout.
        use_api (bool): Use a remote API (True) or local HF server (False).
        api_provider (str): Provider – 'openai' | 'anthropic' | 'google' |
                             'deepseek' | 'local'.
        api_model (str): Model identifier for the chosen provider.
        api_temperature (float): Sampling temperature (ignored for o-series).
        api_max_tokens (int): Max tokens for LLM response.
        compute_ned (bool): Compute NED metric after search.
        ground_truth_eq (str | None): Sympy-parseable ground-truth equation
                                       for NED computation.
    """
    experience_buffer: ExperienceBufferConfig = dataclasses.field(
        default_factory=ExperienceBufferConfig
    )
    num_samplers: int = 1
    num_evaluators: int = 1
    samples_per_prompt: int = 4
    evaluate_timeout_seconds: int = 30

    # --- LLM backend ---
    use_api: bool = False
    api_provider: str = "openai"          # 'openai' | 'anthropic' | 'google' | 'deepseek' | 'local'
    api_model: str = "o4-mini"            # default: best cost-effective math model

    # Generation params (temperature=0 recommended for reasoning models)
    api_temperature: float = 0.7          # set to 0 for o3/o4-mini/deepseek-reasoner
    api_max_tokens: int = 1024

    # --- NED evaluation ---
    compute_ned: bool = False
    ground_truth_eq: Optional[str] = None   # sympy string, e.g. "A * sin(omega * t + phi)"

@dataclasses.dataclass()
class ClassConfig:
    llm_class: Type[sampler.LLM]
    sandbox_class: Type[evaluator.Sandbox]
