"""Configuration for LLM-SR experiments.

Additions over original:
  - api_provider      : which LLM provider ('openai'|'anthropic'|'google'|'deepseek')
  - api_model         : model name (see RECOMMENDED_MATH_MODELS for best options)
  - api_temperature   : sampling temperature (ignored for o-series reasoning models)
  - api_max_tokens    : max tokens per LLM response
  - compute_ned       : compute Normalized Edit Distance after the run
  - ground_truth_eq   : sympy-parseable ground-truth equation string for NED
  - allow_conditionals: signal that the ground truth is piecewise — activates the
                        evaluator branching penalty and buffer filter in llmsr_patches.py
  - conditional_hint  : plain-English hint about which variable drives the split;
                        embedded in the conditional preamble injected into the spec

Best math-focused GenAI models (as of 2025-2026):
  openai     → "o3", "o4-mini"                (OpenAI reasoning series)
  anthropic  → "claude-sonnet-4-6", "claude-opus-4-6"
  google     → "gemini-2.5-pro", "gemini-2.5-flash"
  deepseek   → "deepseek-reasoner"            (DeepSeek-R1 via API)
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Type

from llmsr import sampler
from llmsr import evaluator

# Recommended models per provider (math/reasoning focus)
RECOMMENDED_MATH_MODELS: dict[str, list[str]] = {
    "openai":     ["o3", "o4-mini", "gpt-4o"],
    "anthropic":  ["claude-sonnet-4-6", "claude-opus-4-6"],
    "google":     ["gemini-2.5-pro", "gemini-2.5-flash"],
    "deepseek":   ["deepseek-reasoner", "deepseek-chat"],
    "local":      [],   # served via local engine.py
}

SUPPORTED_PROVIDERS = list(RECOMMENDED_MATH_MODELS.keys())


@dataclasses.dataclass(frozen=True)
class ExperienceBufferConfig:
    """Configures the evolutionary Experience Buffer.

    Args:
        functions_per_prompt (int): Previous hypotheses included in each prompt.
        num_islands (int): Population islands for diversity.
        reset_period (int): Seconds between weakest-island resets.
        cluster_sampling_temperature_init (float): Initial softmax temperature.
        cluster_sampling_temperature_period (int): Temperature decay period.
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
        allow_conditionals (bool): Whether the ground truth is piecewise.
                                    When True, llmsr_patches.py applies:
                                    (1) evaluator branching penalty — smooth
                                        formulas scored *0.85 if no np.where,
                                    (2) buffer filter — only conditional
                                        examples shown in prompts.
                                    Also controls main.py preamble injection.
        conditional_hint (str | None): Plain-English description of which
                                        variable(s) drive the conditional split
                                        and what each branch computes.
                                        Embedded in the spec preamble so the
                                        LLM reads it as domain knowledge.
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

    # --- Conditional / piecewise search ---
    # These two fields are read by llmsr_patches.apply_all_patches() and by
    # main.py._build_conditional_preamble().  They are the single source of
    # truth for whether the run is in piecewise mode.
    allow_conditionals: bool = False          # True → evaluator penalty + buffer filter
    conditional_hint: Optional[str] = None   # embedded in the spec preamble for the LLM


@dataclasses.dataclass()
class ClassConfig:
    llm_class: Type[sampler.LLM]
    sandbox_class: Type[evaluator.Sandbox]