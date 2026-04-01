# LLM-SR — Adapted for Best GenAI Math Models + NED Metric + Piecewise Search

This is an adaptation of [LLM-SR (ICLR 2025 Oral)](https://github.com/salemayedi/LLM-SR) with the following additions:

1. **Multi-provider GenAI support** — OpenAI, Anthropic, Google, DeepSeek.
2. **Normalized Edit Distance (NED)** — structural equation similarity from the [SRSD benchmark](https://github.com/omron-sinicx/srsd-benchmark).
3. **Piecewise / conditional search** — explicit support for discovering equations with `np.where` / `np.maximum` branching.
4. **Bug fix** — dataset loading now uses column name instead of position, so `y` can be anywhere in the CSV.

---

## File Overview

| File | Status | What changed |
|------|--------|-------------|
| `main.py` | **Updated** | Bug fix (column name loading); `--target_col`, `--allow_conditionals`, `--conditional_hint` CLI args; passes new fields to `Config`; calls `apply_all_patches()` before pipeline |
| `llmsr/config.py` | **Updated** | New fields: `api_provider`, `api_temperature`, `api_max_tokens`, `compute_ned`, `ground_truth_eq`, `allow_conditionals`, `conditional_hint`; updated model names |
| `llmsr/sampler.py` | **Updated** | Multi-provider dispatch: `_call_openai`, `_call_anthropic`, `_call_google`, `_call_deepseek` |
| `llmsr/ned_metric.py` | **Updated** | Added `np.where→Piecewise`, `np.maximum→Max`, `np.minimum→Min`; multi-line return extractor for piecewise bodies |
| `llmsr_patches.py` | **New** | Runtime monkey-patches: evaluator branching penalty (×0.85 for smooth formulas) + buffer example filter; self-test included |
| `specs/specification_surrender_value.txt` | **New** | Specification for the insurance surrender value dataset with 3-branch skeleton |
| `requirements.txt` | **Updated** | Added `openai`, `anthropic`, `google-generativeai`, `sympy`, `zss` |
| `run_llmsr.sh` | **Updated** | Example commands for all providers including piecewise flags |

---

## Recommended Models

| Provider | Model | Notes |
|----------|-------|-------|
| **OpenAI** | `o3` | Highest reasoning capability; set `--api_temperature 0` |
| **OpenAI** | `o4-mini` | Best cost/math balance; set `--api_temperature 0` |
| **Anthropic** | `claude-sonnet-4-6` | Fast, strong at code + math |
| **Anthropic** | `claude-opus-4-6` | Highest Anthropic capability |
| **Google** | `gemini-2.5-pro` | Strong math, large context window |
| **DeepSeek** | `deepseek-reasoner` | R1-based; excellent math, very low cost; set `--api_temperature 0` |

---

## Installation

```bash
conda create -n llmsr python=3.11.7
conda activate llmsr
pip install -r requirements.txt
```

Set your API key before running:

```bash
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
export GOOGLE_API_KEY=AIza...
export DEEPSEEK_API_KEY=...
```

---

## Project Layout

```
your_project/
├── main.py                                   ← entry point
├── llmsr_patches.py                          ← piecewise patches (put here, next to main.py)
├── run_llmsr.sh
├── requirements.txt
├── data/
│   └── <problem_name>/
│       └── train.csv                         ← y can be any column
├── specs/
│   └── specification_<problem_name>.txt
├── logs/
└── llmsr/                                    ← original LLM-SR package
    ├── __init__.py
    ├── config.py                             ← updated
    ├── sampler.py                            ← updated
    ├── evaluator.py                          ← original (patched at runtime)
    ├── buffer.py                             ← original (patched at runtime)
    ├── pipeline.py                           ← original
    └── ned_metric.py                         ← updated
```

---

## Quick Start

### Standard run (any provider)
```bash
# OpenAI o3
export OPENAI_API_KEY=sk-...
python main.py \
  --use_api True --api_provider openai --api_model o3 --api_temperature 0 \
  --problem_name oscillator1 \
  --spec_path specs/specification_oscillator1.txt \
  --target_col y \
  --log_path ./logs/osc1_o3 \
  --compute_ned \
  --ground_truth_eq "A * sin(omega * t + phi)"

# DeepSeek-R1 (best math at lowest cost)
export DEEPSEEK_API_KEY=...
python main.py \
  --use_api True --api_provider deepseek --api_model deepseek-reasoner --api_temperature 0 \
  --problem_name oscillator1 \
  --spec_path specs/specification_oscillator1.txt \
  --target_col y \
  --log_path ./logs/osc1_deepseek

# Anthropic Claude Sonnet 4.6
export ANTHROPIC_API_KEY=sk-ant-...
python main.py \
  --use_api True --api_provider anthropic --api_model claude-sonnet-4-6 \
  --problem_name oscillator1 \
  --spec_path specs/specification_oscillator1.txt \
  --target_col y \
  --log_path ./logs/osc1_claude
```

### Piecewise / conditional formula
Use this when the ground truth has branches (e.g. `np.where`, `np.maximum`):

```bash
export ANTHROPIC_API_KEY=sk-ant-...

HINT="x9 is binary (0=full surrender, 1=partial). x10 is contract type (1,5,8,14).
  Branch A — x9=1 or x10 in {5,8}: y = 0.98*x1.
  Branch B — x9=0, x10=14: y = 0.975*x1.
  Branch C — x9=0, x10=1: y = max(x1*(1-x0), x3-x4). Use np.where() and np.maximum()."

python main.py \
  --use_api True --api_provider anthropic --api_model claude-sonnet-4-6 \
  --problem_name surrender_value \
  --spec_path specs/specification_surrender_value.txt \
  --target_col y \
  --allow_conditionals \
  --conditional_hint "$HINT" \
  --log_path ./logs/sv_claude \
  --compute_ned \
  --ground_truth_eq "Piecewise((x1*0.98,(x9>0)|(x10>1)),(Max(x1*(1-x0),x3-x4),True))"
```

---

## Bug Fix: Column Name Loading

The original LLM-SR code loaded the dataset positionally:
```python
data = np.array(df)
X = data[:, :-1]   # all columns except last
y = data[:, -1]    # ASSUMES y is the last column — silently wrong otherwise
```

The fix selects by name:
```python
feature_cols = [c for c in df.columns if c != args.target_col]
X = df[feature_cols].to_numpy(dtype=float)
y = df[args.target_col].to_numpy(dtype=float)
```

Pass `--target_col y` (default) or `--target_col <name>` to specify your target column.

---

## Piecewise / Conditional Search

When the ground truth has branches controlled by categorical or binary variables,
pass `--allow_conditionals`. This activates four layers of support:

### Layer 1 — Conditional preamble injected before the spec
The LLM sees this at the top of every prompt:
```
# SEARCH SPACE CONSTRAINT — Piecewise / conditional equations required
# You MUST use: np.where(condition, a, b)  /  np.maximum(a, b)
# Do NOT write a single smooth formula.
# [your --conditional_hint text here]
```

### Layer 2 — `--conditional_hint`
Describe which variable drives the split and what each branch computes.
The more precise this is, the faster the search converges.

### Layer 3 — Specification skeleton
Write a `return np.where(...)` skeleton in your spec file so the LLM
has a concrete starting point.

### Layer 4 — `llmsr_patches.py` (applied automatically)
- **Evaluator patch**: wraps `Sandbox.run()` — smooth formulas (no `np.where`) scored ×0.85 before the score reaches the buffer
- **Buffer patch**: wraps `ExperienceBuffer.get_prompt()` — filters examples to `np.where`-containing ones; falls back to all if none exist yet

To verify the patches work without running a full experiment:
```bash
python llmsr_patches.py   # self-test with mock objects, no API needed
```

---

## NED Metric

**Normalized Edit Distance** measures structural similarity between the discovered equation
and the ground truth using tree edit distance over sympy expression trees.

```
NED = tree_edit_distance(T_pred, T_gt) / max(|T_pred|, |T_gt|)

  0 = structurally identical
  1 = maximally different
```

All numeric constants are collapsed to `const`. `np.where` converts to sympy `Piecewise`,
`np.maximum` to `Max` — so piecewise equations are compared correctly.

### Integrated (at end of run)
```bash
# Standard equation:
--compute_ned --ground_truth_eq "A * sin(omega * t + phi)"

# Piecewise equation:
--compute_ned --ground_truth_eq "Piecewise((x1*0.98,(x9>0)|(x10>1)),(Max(x1*(1-x0),x3-x4),True))"
```

### Post-hoc (Python API)
```python
from llmsr.ned_metric import compute_ned, compute_ned_from_func_body

# From two sympy strings:
ned = compute_ned("A * sin(omega * x + phi)", "A * cos(omega * x)")
print(ned)   # e.g. 0.333

# From a raw LLM-SR numpy function body (handles multi-line np.where):
body = """
    return np.where(
        (x9 == 1) | (x10 == 5),
        0.98 * x1,
        np.maximum(x1*(1-x0), x3-x4)
    )
"""
ned = compute_ned_from_func_body(body, "Piecewise((x1*const,x9>0),(Max(x1*(1-x0),x3-x4),True))")
print(ned)
```

---

## Adding a New Dataset

1. **Save your CSV** — `y` can be any column:
   ```
   data/<problem_name>/train.csv
   ```

2. **Write a specification file** — `specs/specification_<problem_name>.txt`:
   - Describe every variable clearly
   - If the formula is piecewise, include the branch structure in the docstring
   - Provide a skeleton `equation(inputs)` function

3. **Run with `--target_col y`** to avoid the column-order bug

4. **Add `--allow_conditionals`** if branches exist, plus `--conditional_hint`

5. **Evaluate with `--compute_ned`** for structural quality beyond R²

---

## Credits

- Original LLM-SR: Shojaee et al., ICLR 2025 — https://github.com/deep-symbolic-mathematics/LLM-SR
- NED metric: Matsubara et al., DMLR 2024 — https://github.com/omron-sinicx/srsd-benchmark