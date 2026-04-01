"""
LLM-SR main entry point — adapted for best GenAI math models + NED metric.

Changes vs. original LLM-SR

BUG FIX:
  Dataset loading now uses the column NAME (--target_col) instead of
  positional slicing (data[:, -1]).  The original code assumed y was always
  the last column; your CSV has y as the first data column, which would have
  silently used the wrong column as the target.

NEW CLI ARGUMENTS:
  --target_col          Name of the target column (default: 'y').
                        Works regardless of column order in the CSV.

  --allow_conditionals  Inject a preamble into the specification that
                        explicitly tells the LLM it may use np.where() and
                        if/else branching.  Essential when the ground truth
                        is a piecewise / conditional formula.
                        THIS IS WHERE THE CONDITION IS ADDED FOR THE LLM.

  --conditional_hint    Free-text hint appended to the preamble describing
                        which variable drives the split and what each branch
                        means.  The LLM reads this as part of its prompt.
                        THIS IS WHERE YOU GUIDE THE LLM ABOUT THE BRANCHES.

  --api_provider        openai | anthropic | google | deepseek
  --api_model           Model name (see RECOMMENDED_MATH_MODELS in config.py)
  --api_temperature     Sampling temperature (set 0 for reasoning models)
  --api_max_tokens      Max tokens per LLM response
  --compute_ned         Compute Normalized Edit Distance after search
  --ground_truth_eq     Sympy-parseable ground-truth equation for NED

Required environment variables:
  OPENAI_API_KEY        for --api_provider openai
  ANTHROPIC_API_KEY     for --api_provider anthropic
  GOOGLE_API_KEY        for --api_provider google
  DEEPSEEK_API_KEY      for --api_provider deepseek


Example — surrender value with piecewise conditional formula:

  export ANTHROPIC_API_KEY=sk-ant-...
  python main.py \\
    --use_api True \\
    --api_provider anthropic \\
    --api_model claude-sonnet-4-6 \\
    --problem_name surrender_value \\
    --spec_path specs/specification_surrender_value.txt \\
    --target_col y \\
    --allow_conditionals \\
    --conditional_hint "x9 is binary (0=full surrender, 1=partial). x10 is contract
      type (1,5,8,14). For partial (x9=1) or contract types 5 and 8: y=0.98*x1.
      For full surrender (x9=0) on contract type 1: y=max(x1*(1-x0), x3-x4).
      Use np.where() for branching and np.maximum() for the guarantee." \\
    --compute_ned \\
    --ground_truth_eq "Piecewise((x1*0.98,(x9>0)|(x10>1)),(Max(x1*(1-x0),x3-x4),True))"
"""

import os
import logging
from argparse import ArgumentParser

import numpy as np
import pandas as pd
import torch

from llmsr import pipeline
from llmsr import config as config_module
from llmsr import sampler
from llmsr import evaluator
from llmsr import buffer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


#
# Conditional preamble injected at the TOP of the specification.
#
# WHY AT THE TOP:
#   LLM-SR builds each prompt as:
#       [specification text]  +  [previous best equations as examples]
#   By prepending the preamble to the specification, the LLM sees the
#   branching instruction before the function skeleton and before any
#   example equations.  This means EVERY generated candidate is shaped
#   by the conditional constraint from sample 1 onward.
#
# HOW TO CUSTOMISE:
#   Pass --conditional_hint "..." with a plain-English description of which
#   variables control the branches and what each branch computes.
#   The hint is embedded verbatim inside the preamble as a comment, so the
#   LLM reads it as domain knowledge about the problem structure.

_CONDITIONAL_PREAMBLE_TEMPLATE = """\
# SEARCH SPACE CONSTRAINT — Piecewise / conditional equations required
#
# The equation you are searching for is PIECEWISE.  Different sub-formulas
# apply to different subsets of the data, controlled by categorical or
# binary input variables.
#
# You MUST use conditional branching in every candidate you propose.
#
# Preferred patterns (vectorised, work on numpy arrays):
#
#   np.where(condition, value_if_true, value_if_false)
#   np.where(cond1, val1, np.where(cond2, val2, val3))   # nested branches
#   np.maximum(a, b)      # element-wise max — useful for guarantee floors
#   np.minimum(a, b)      # element-wise min
#
# Do NOT write a single smooth closed-form expression.
# The data has hard structural breaks that a smooth formula cannot capture.
#
{hint_block}\

"""


def _build_conditional_preamble(hint: str | None) -> str:
    """Return the formatted preamble string, embedding the hint if provided."""
    if hint:
        lines = "\n".join(f"# {line.strip()}" for line in hint.strip().splitlines())
        hint_block = f"# Domain knowledge (from the problem owner):\n{lines}\n#\n"
    else:
        hint_block = ""
    return _CONDITIONAL_PREAMBLE_TEMPLATE.format(hint_block=hint_block)


# CLI

parser = ArgumentParser(description="LLM-SR: Actuarial Equation Discovery")

# dataset / problem
parser.add_argument("--problem_name", type=str, default="oscillator1",
                    help="Problem name — must match a folder under data/")
parser.add_argument("--spec_path", type=str, default=None,
                    help="Path to the prompt specification .txt file")
parser.add_argument("--log_path", type=str, default="./logs/run",
                    help="Directory for run logs and checkpoints")
parser.add_argument("--run_id", type=int, default=1)

# target column — BUG FIX
parser.add_argument(
    "--target_col", type=str, default="y",
    help=(
        "Name of the target column in the CSV (default: 'y'). "
        "BUG FIX: original code used data[:,-1] and would pick the wrong "
        "column when y is not last. Now selects by column name."
    ),
)

# conditional search space
# These two arguments together control what the LLM is told about the
# structure of the equation it should discover.
parser.add_argument(
    "--allow_conditionals", action="store_true",
    help=(
        "Prepend a preamble to the specification telling the LLM that "
        "np.where / np.maximum / if-else branching is required. "
        "Use whenever the ground truth is piecewise."
    ),
)
parser.add_argument(
    "--conditional_hint", type=str, default=None,
    help=(
        "Plain-English description of which variable(s) drive the "
        "conditional split and what each branch computes. "
        "Embedded in the preamble so the LLM reads it as domain knowledge. "
        "The more precise this is, the faster the search converges."
    ),
)

# LLM backend
parser.add_argument("--port", type=int, default=None,
                    help="Local HF server port (used when --use_api False)")
parser.add_argument("--use_api", type=lambda x: x.lower() == "true", default=False,
                    help="True = remote API; False = local HF server")
parser.add_argument(
    "--api_provider", type=str, default="openai",
    choices=list(config_module.RECOMMENDED_MATH_MODELS.keys()),
    help="LLM provider: openai | anthropic | google | deepseek | local",
)
parser.add_argument(
    "--api_model", type=str, default="o4-mini",
    help=(
        "Model name for the chosen provider.\n"
        "Best math models:\n"
        "  openai    → o3, o4-mini\n"
        "  anthropic → claude-sonnet-4-6, claude-opus-4-6\n"
        "  google    → gemini-2.5-pro, gemini-2.5-flash\n"
        "  deepseek  → deepseek-reasoner"
    ),
)
parser.add_argument("--api_temperature", type=float, default=0.7,
                    help="Sampling temperature (set 0 for o3/o4-mini/deepseek-reasoner)")
parser.add_argument("--api_max_tokens", type=int, default=1024,
                    help="Max tokens per LLM response")

# NED metric
parser.add_argument("--compute_ned", action="store_true",
                    help="Compute Normalized Edit Distance after search")
parser.add_argument(
    "--ground_truth_eq", type=str, default=None,
    help=(
        "Sympy-parseable ground-truth equation (required with --compute_ned). "
        "Piecewise example: "
        "\"Piecewise((x1*0.98,(x9>0)|(x10>1)),(Max(x1*(1-x0),x3-x4),True))\""
    ),
)

args = parser.parse_args()


# Main

if __name__ == "__main__":

    # validate 
    if args.spec_path is None:
        parser.error("--spec_path is required.")
    if args.compute_ned and args.ground_truth_eq is None:
        parser.error("--compute_ned requires --ground_truth_eq.")

    #log setup info
    if args.use_api:
        recommended = config_module.RECOMMENDED_MATH_MODELS.get(args.api_provider, [])
        if recommended and args.api_model not in recommended:
            logger.warning(
                "Model '%s' is not in the recommended list for '%s'. "
                "Recommended: %s", args.api_model, args.api_provider, recommended,
            )
        logger.info("Provider: %s  |  Model: %s", args.api_provider, args.api_model)
    else:
        logger.info("Local LLM server on port %s", args.port)

    if args.allow_conditionals:
        logger.info(
            "Conditional preamble ENABLED — LLM will be instructed to use "
            "np.where / np.maximum / branching. Hint: %s",
            args.conditional_hint or "(none provided)",
        )

    # build config 
    class_config = config_module.ClassConfig(
        llm_class=sampler.LocalLLM,
        sandbox_class=evaluator.LocalSandbox,
    )
    cfg = config_module.Config(
        use_api=args.use_api,
        api_provider=args.api_provider,
        api_model=args.api_model,
        api_temperature=args.api_temperature,
        api_max_tokens=args.api_max_tokens,
        compute_ned=args.compute_ned,
        ground_truth_eq=args.ground_truth_eq,
        # Piecewise / conditional fields — read by llmsr_patches + preamble builder
        allow_conditionals=args.allow_conditionals,
        conditional_hint=args.conditional_hint,
    )

    # load specification
    with open(args.spec_path, encoding="utf-8") as f:
        specification = f.read()

    # inject conditional preamble 
    # The preamble is prepended so it appears BEFORE the function skeleton
    # in every prompt.  The LLM therefore sees the branching requirement
    # as its first instruction, before any variable descriptions or examples.
    if args.allow_conditionals:
        preamble = _build_conditional_preamble(args.conditional_hint)
        specification = preamble + specification
        logger.info("Injected conditional preamble (%d chars).", len(preamble))

    # load dataset (by column NAME — bug fix)
    # ORIGINAL (buggy): data = np.array(df); X = data[:,:-1]; y = data[:,-1]
    # This silently picks the wrong target when y is not the last column.
    # FIX: select by name using --target_col (default 'y').
    csv_path = f"./data/{args.problem_name}/train.csv"
    df = pd.read_csv(csv_path)

    if args.target_col not in df.columns:
        raise ValueError(
            f"Target column '{args.target_col}' not found in '{csv_path}'. "
            f"Available: {df.columns.tolist()}"
        )

    feature_cols = [c for c in df.columns if c != args.target_col]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[args.target_col].to_numpy(dtype=float).reshape(-1)

    logger.info(
        "Dataset: %d rows | %d features | target='%s'",
        len(y), X.shape[1], args.target_col,
    )
    logger.info("Feature columns: %s", feature_cols)

    if "torch" in args.spec_path:
        X = torch.Tensor(X)
        y = torch.Tensor(y)

    dataset = {"data": {"inputs": X, "outputs": y}}

    # apply piecewise patches (evaluator penalty + buffer filter) 
    # llmsr_patches reads cfg.allow_conditionals — inert when False
    from llmsr_patches import apply_all_patches
    apply_all_patches(evaluator, buffer, cfg)

    #  run LLM-SR 
    best_result = pipeline.main(
        specification=specification,
        inputs=dataset,
        config=cfg,
        max_sample_nums=10_000,
        class_config=class_config,
        log_dir=args.log_path,
    )

    #  NED evaluation 
    if args.compute_ned:
        from llmsr.ned_metric import compute_ned_from_func_body

        gt_eq = args.ground_truth_eq
        logger.info("Ground-truth for NED: %s", gt_eq)

        if isinstance(best_result, str) and best_result.strip():
            ned_val = compute_ned_from_func_body(best_result, gt_eq)
            logger.info("NED = %.4f", ned_val)
            print(f"\n{'='*60}")
            print(f"  Normalized Edit Distance (NED) = {ned_val:.4f}")
            print(f"  (0 = structurally identical, 1 = maximally different)")
            print(f"{'='*60}\n")
        else:
            logger.warning(
                "pipeline.main did not return a parseable function body string. "
                "Return value: %s", repr(best_result),
            )
            logger.info(
                "Post-hoc NED:\n"
                "  from llmsr.ned_metric import compute_ned_from_func_body\n"
                "  ned = compute_ned_from_func_body(best_body, '%s')", gt_eq,
            )