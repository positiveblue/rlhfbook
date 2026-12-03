"""Learned reward (test 7 reward model), registered for mlx-lm-lora GRPO: this is RLHF/RLAIF proper.
The dataset's `answer` field carries the abstract. The RM is loaded once, frozen, in eval mode.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlx_lm_lora.trainer.grpo_reward_functions import register_reward_function  # noqa: E402

_RM = None


def _rm():
    global _RM
    if _RM is None:
        from shared.rm import build
        rm, tok = build(train=False)
        rm.freeze()
        _RM = (rm, tok)
    return _RM


@register_reward_function("rm_score")
def rm_score(prompts, completions, answer, types=None):
    from shared.rm import score
    rm, tok = _rm()
    return score(rm, tok, list(zip(answer, completions)))


@register_reward_function("rm_gated")
def rm_gated(prompts, completions, answer, types=None):
    """RM score minus a fixed penalty when the answer breaks the task's hard rules (format,
    <=3 bullets, method line, <=60 words) — learned reward for quality, rules as a guardrail."""
    from shared.task import check
    keys = types if types is not None else [None] * len(completions)
    rm = rm_score(prompts, completions, answer, types)
    return [r - (0.0 if check(c, a, k)["pass"] else 3.0) for r, c, a, k in zip(rm, completions, answer, keys)]
