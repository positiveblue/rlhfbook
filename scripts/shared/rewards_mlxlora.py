"""Verifiable task reward, registered for mlx-lm-lora GRPO (--reward-functions-file).
The dataset's `answer` field carries the abstract and `type` the paper key, so the checker
verifies the method name against the labelled gold aliases (data/methods.json).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlx_lm_lora.trainer.grpo_reward_functions import register_reward_function  # noqa: E402

from shared.task import reward  # noqa: E402


@register_reward_function("task_constraints")
def task_constraints(prompts, completions, answer, types=None):
    keys = types if types is not None else [None] * len(completions)
    return [reward(c, a, k) for c, a, k in zip(completions, answer, keys)]
