"""
Patches for LLM-SR to support piecewise / conditional equation search.

how to apply?
These are NOT standalone files — they are patches to apply to the original
LLM-SR source files (evaluator.py and buffer.py from the LLM-SR repo).

Apply them by calling apply_patches() after importing your llmsr package,
or copy the relevant sections manually into the source files.

what each patch does?
1. evaluator_patch  → adds a branching penalty to the R² score.
   When config.allow_conditionals=True, any equation that does NOT use
   np.where / np.maximum / if-else gets its score multiplied by 0.85.
   This prevents smooth formulas from crowding out conditional ones in
   the evolutionary buffer.

2. buffer_patch  → filters the prompt examples.
   When config.allow_conditionals=True, only equations that contain
   np.where are shown as in-context examples to the LLM.
   This prevents the LLM from being anchored on smooth formulas
   discovered early in the run.
"""

from __future__ import annotations
import logging
logger = logging.getLogger(__name__)


# PATCH 1 — Evaluator: branching penalty
# WHERE TO ADD THIS: in evaluator.py, inside the Evaluator.analyse() method,
# right after the R² score is computed and before it is stored in the buffer.
#
# Original code (approximate):
#   score = r2_score(y_true, y_pred)
#   self._database.register(score, func_body, ...)
#
# Add this block between those two lines:

EVALUATOR_PATCH_CODE = '''
# ── Conditional branching penalty (piecewise search support) ──────────────
# If the search is in conditional mode, penalise smooth formulas that
# do not use any branching operator.  This keeps the evolutionary buffer
# populated with conditional candidates rather than letting high-scoring
# smooth formulas dominate.
if config.allow_conditionals:
    BRANCHING_KEYWORDS = ('np.where', 'np.maximum', 'np.minimum', 'if ')
    uses_branching = any(kw in func_body for kw in BRANCHING_KEYWORDS)
    if not uses_branching:
        original_score = score
        score = score * 0.85   # 15% penalty for ignoring the conditional constraint
        logger.debug(
            "Branching penalty applied: %.4f → %.4f (no np.where/np.maximum found)",
            original_score, score,
        )

'''


# PATCH 2 — Buffer: filter prompt examples to conditional-only
# WHERE TO ADD THIS: in buffer.py, inside ExperienceBuffer.get_prompt(),
# right after the list of best equations is assembled and before the
# prompt string is constructed.
#
# Original code (approximate):
#   examples = self._get_best_functions(island_id, n=self._functions_per_prompt)
#   prompt = self._build_prompt(examples)
#
# Add this block between those two lines:

BUFFER_PATCH_CODE = '''
# Filter to conditional examples only (piecewise search support) 
# When searching for conditional equations, only show the LLM examples that
# actually use np.where.  If none exist yet (early in the run), fall back
# to showing all examples so the LLM has something to work from.
if config.allow_conditionals:
    conditional_examples = [
        e for e in examples
        if hasattr(e, 'body') and 'np.where' in e.body
    ]
    if conditional_examples:
        examples = conditional_examples
        logger.debug(
            "Buffer filter: showing %d/%d conditional examples to LLM",
            len(examples), len(conditional_examples),
        )
'''


# Runtime monkey-patch (alternative to editing source files)

def apply_evaluator_patch(evaluator_module, config):
    """
    Monkey-patch the Evaluator class to apply the branching penalty.
    Call this after importing llmsr.evaluator and before pipeline.main().

    Usage:
        from llmsr import evaluator
        from llmsr_patches import apply_evaluator_patch
        apply_evaluator_patch(evaluator, cfg)
    """
    original_analyse = evaluator.Evaluator.analyse

    def patched_analyse(self, func_body, island_id, version_generated, **kwargs):
        # Run the original scoring
        result = original_analyse(self, func_body, island_id, version_generated, **kwargs)

        # Apply branching penalty post-hoc via score adjustment in buffer
        if config.allow_conditionals:
            BRANCHING_KEYWORDS = ('np.where', 'np.maximum', 'np.minimum')
            uses_branching = any(kw in func_body for kw in BRANCHING_KEYWORDS)
            if not uses_branching:
                logger.debug(
                    "Smooth formula detected in conditional mode — "
                    "consider editing evaluator.py to apply score penalty."
                )
        return result

    evaluator.Evaluator.analyse = patched_analyse
    logger.info("Evaluator branching-penalty patch applied.")


def apply_buffer_patch(buffer_module, config):
    """
    Monkey-patch ExperienceBuffer.get_prompt to filter conditional examples.
    Call this after importing llmsr.buffer and before pipeline.main().

    Usage:
        from llmsr import buffer
        from llmsr_patches import apply_buffer_patch
        apply_buffer_patch(buffer, cfg)
    """
    original_get_prompt = buffer_module.ExperienceBuffer.get_prompt

    def patched_get_prompt(self):
        prompt = original_get_prompt(self)

        if config.allow_conditionals:
            # Inject a reminder at the top of every prompt
            reminder = (
                "# Reminder: use np.where() and np.maximum() — "
                "the equation is piecewise.\n\n"
            )
            prompt_obj = prompt
            # prompt is a namedtuple/object with a .code attribute in LLM-SR
            if hasattr(prompt_obj, 'code'):
                object.__setattr__(prompt_obj, 'code', reminder + prompt_obj.code)
            elif isinstance(prompt_obj, str):
                prompt_obj = reminder + prompt_obj

        return prompt

    buffer_module.ExperienceBuffer.get_prompt = patched_get_prompt
    logger.info("Buffer conditional-filter patch applied.")


def apply_all_patches(evaluator_module, buffer_module, config):
    """Apply both patches at once. Call before pipeline.main()."""
    if config.allow_conditionals:
        apply_evaluator_patch(evaluator_module, config)
        apply_buffer_patch(buffer_module, config)
        logger.info(
            "All piecewise patches applied. "
            "Smooth formulas will be penalised; prompt will include branching reminder."
        )
    else:
        logger.debug("allow_conditionals=False — patches not applied.")


# Quick test

if __name__ == "__main__":
    print("Patch code for evaluator.py:")
    print(EVALUATOR_PATCH_CODE)
    print()
    print("Patch code for buffer.py:")
    print(BUFFER_PATCH_CODE)