"""GSM8K exact-answer reward for mlx-lm-lora GRPO (dataset `answer` = gold number)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mlx_lm_lora.trainer.grpo_reward_functions import register_reward_function  # noqa: E402

from shared.math_task import reward  # noqa: E402


@register_reward_function("gsm8k_correct")
def gsm8k_correct(prompts, completions, answer, types=None):
    return [reward(c, a) for c, a in zip(completions, answer)]
