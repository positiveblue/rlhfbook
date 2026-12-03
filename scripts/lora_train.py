"""mlx-lm-lora CLI behind the memory guard. Same arguments as `mlx_lm_lora.train`.

GRPO_PRETEMPLATED=1: GRPO `prompt` fields are already chat-templated strings and are tokenized
as-is. Without it the library wraps each prompt in its own "think step by step" system prompt,
which the SFT model never saw.
GRPO_TRACE / GRPO_ADV: see _patched below (rollout logging, advantage ablations).
"""

import os

from shared.safety import guard

guard()

if os.environ.get("GRPO_PRETEMPLATED"):
    from functools import partialmethod  # noqa: E402

    from mlx_lm_lora.trainer import datasets  # noqa: E402

    datasets.GRPODataset.__init__ = partialmethod(datasets.GRPODataset.__init__, text_completion_key="prompt")

if os.environ.get("GRPO_TRACE") or os.environ.get("GRPO_ADV"):
    import json  # noqa: E402

    import mlx.core as mx  # noqa: E402
    import numpy as np  # noqa: E402
    from mlx_lm_lora.trainer import grpo_trainer as gt  # noqa: E402

    _orig, _step = gt.calculate_rewards_and_advantages, [0]

    def _patched(reward_funcs, expanded_prompts, all_completion_texts, expanded_answers, expanded_types,
                 batch_indices, unique_prompt_indices, reward_weights=None):
        """GRPO_TRACE=file: log every rollout (texts, rewards, advantages) for the talk's trace slide.
        GRPO_ADV=nostd: advantage = r - group mean (no std scaling); =nobaseline: advantage = r (REINFORCE, no baseline)."""
        raw = []

        def wrap(fn):
            def g(*a, **k):
                out = fn(*a, **k); raw.append(list(out)); return out
            g.__name__ = fn.__name__
            return g
        adv, metrics = _orig([wrap(fn) for fn in reward_funcs], expanded_prompts, all_completion_texts, expanded_answers,
                             expanded_types, batch_indices, unique_prompt_indices, reward_weights)
        w = reward_weights or [1.0] * len(raw)
        r = np.sum([np.nan_to_num(np.asarray(x, dtype=np.float64)) * wi for x, wi in zip(raw, w)], axis=0)
        mode = os.environ.get("GRPO_ADV")
        if mode in ("nostd", "nobaseline"):
            a = np.zeros_like(r)
            for idx in set(batch_indices):
                ii = [i for i, b in enumerate(batch_indices) if b == idx]
                a[ii] = r[ii] - (r[ii].mean() if mode == "nostd" else 0.0)
            adv = mx.array(a, dtype=mx.float32)
        if os.environ.get("GRPO_TRACE"):
            _step[0] += 1
            with open(os.environ["GRPO_TRACE"], "a") as fh:
                fh.write(json.dumps({"step": _step[0], "prompt_idx": list(map(int, batch_indices)),
                                     "answer": expanded_answers[0][:200], "texts": all_completion_texts,
                                     "rewards": r.tolist(), "advantages": np.asarray(adv).tolist()}) + "\n")
        return adv, metrics

    gt.calculate_rewards_and_advantages = _patched

from mlx_lm_lora.train import main  # noqa: E402

main()
