#!/usr/bin/env bash
# run_llmsr.sh — example commands for every supported provider
# ============================================================
# Activate your environment first:
#   conda activate llmsr

PROBLEM="oscillator1"
SPEC="specs/specification_oscillator1.txt"
LOG="./logs/${PROBLEM}"
GT_EQ="A * sin(omega * t + phi)"   # ground-truth for NED; adjust per problem

# ──────────────────────────────────────────────────────────────────────────
# 1. OpenAI  o4-mini  (best cost/math balance, reasoning model)
# ──────────────────────────────────────────────────────────────────────────
# export OPENAI_API_KEY=sk-...
# python main.py \
#   --use_api True \
#   --api_provider openai \
#   --api_model o4-mini \
#   --api_temperature 0 \
#   --problem_name $PROBLEM \
#   --spec_path $SPEC \
#   --log_path ${LOG}_o4mini \
#   --compute_ned \
#   --ground_truth_eq "$GT_EQ"

# ──────────────────────────────────────────────────────────────────────────
# 2. OpenAI  o3  (highest-capability reasoning model)
# ──────────────────────────────────────────────────────────────────────────
# export OPENAI_API_KEY=sk-...
# python main.py \
#   --use_api True \
#   --api_provider openai \
#   --api_model o3 \
#   --api_temperature 0 \
#   --problem_name $PROBLEM \
#   --spec_path $SPEC \
#   --log_path ${LOG}_o3 \
#   --compute_ned \
#   --ground_truth_eq "$GT_EQ"

# ──────────────────────────────────────────────────────────────────────────
# 3. Anthropic  claude-sonnet-4-5  (strong math + coding, fast)
# ──────────────────────────────────────────────────────────────────────────
# export ANTHROPIC_API_KEY=sk-ant-...
# python main.py \
#   --use_api True \
#   --api_provider anthropic \
#   --api_model claude-sonnet-4-5 \
#   --api_temperature 0.7 \
#   --problem_name $PROBLEM \
#   --spec_path $SPEC \
#   --log_path ${LOG}_sonnet \
#   --compute_ned \
#   --ground_truth_eq "$GT_EQ"

# ──────────────────────────────────────────────────────────────────────────
# 4. Anthropic  claude-opus-4-5  (highest-capability Anthropic model)
# ──────────────────────────────────────────────────────────────────────────
# export ANTHROPIC_API_KEY=sk-ant-...
# python main.py \
#   --use_api True \
#   --api_provider anthropic \
#   --api_model claude-opus-4-5 \
#   --api_temperature 0.7 \
#   --problem_name $PROBLEM \
#   --spec_path $SPEC \
#   --log_path ${LOG}_opus

# ──────────────────────────────────────────────────────────────────────────
# 5. Google  gemini-2.5-pro  (strong math, large context)
# ──────────────────────────────────────────────────────────────────────────
# export GOOGLE_API_KEY=AIza...
# python main.py \
#   --use_api True \
#   --api_provider google \
#   --api_model gemini-2.5-pro \
#   --api_temperature 0.7 \
#   --problem_name $PROBLEM \
#   --spec_path $SPEC \
#   --log_path ${LOG}_gemini

# ──────────────────────────────────────────────────────────────────────────
# 6. DeepSeek-R1  (reasoning model, excellent math, very low cost)
# ──────────────────────────────────────────────────────────────────────────
# export DEEPSEEK_API_KEY=...
# python main.py \
#   --use_api True \
#   --api_provider deepseek \
#   --api_model deepseek-reasoner \
#   --api_temperature 0 \
#   --problem_name $PROBLEM \
#   --spec_path $SPEC \
#   --log_path ${LOG}_deepseek \
#   --compute_ned \
#   --ground_truth_eq "$GT_EQ"

# ──────────────────────────────────────────────────────────────────────────
# 7. Local open-source model (original behaviour, unchanged)
# ──────────────────────────────────────────────────────────────────────────
# Start server first:
#   python llm_engine/engine.py --model_path mistralai/Mixtral-8x7B-Instruct-v0.1 \
#                                --gpu_ids 0 --port 5000 --quantization
#
# python main.py \
#   --use_api False \
#   --problem_name $PROBLEM \
#   --spec_path $SPEC \
#   --log_path ${LOG}_mixtral

# ──────────────────────────────────────────────────────────────────────────
# NED-only post-hoc evaluation example (Python snippet)
# ──────────────────────────────────────────────────────────────────────────
# from llmsr.ned_metric import compute_ned_from_func_body, compute_ned
#
# # From a saved function body string:
# best_body = "    params, _ = scipy.optimize.curve_fit(...)\n    return A * np.sin(omega * x + phi)\n"
# ned = compute_ned_from_func_body(best_body, "A * sin(omega * x + phi)")
# print(f"NED = {ned:.4f}")
#
# # Directly from two sympy strings:
# ned = compute_ned("A * sin(omega * x + phi)", "A * cos(omega * x)")
# print(f"NED = {ned:.4f}")

echo "Uncomment one of the sections above to run."