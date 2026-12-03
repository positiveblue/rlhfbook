"""Reward model (test 7): SFT backbone + LoRA + scalar head on the final token. Shared by
t07_reward_model.py (training/eval) and the RM reward function for GRPO (RLHF).
Call enable_memory_safe_recurrences() before build(train=True)."""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

from shared.common import ROOT
from shared.task import user_prompt

BACKBONE = ROOT / "models/qwen35-08b-sft40"
RUN = ROOT / "runs/t07_rm"
IM_END, MAX_LEN = 248046, 1024


class RewardModel(nn.Module):
    def __init__(self, lm, hidden):
        super().__init__()
        self.lm = lm
        self.head = nn.Linear(hidden, 1)
        self.head.weight = mx.zeros_like(self.head.weight)
        self.head.bias = mx.zeros_like(self.head.bias)

    def __call__(self, x, last):
        h = self.lm.language_model.model(x)  # final-norm hidden states, (B, L, H)
        return self.head(h[mx.arange(x.shape[0]), last].astype(mx.float32)).squeeze(-1)


def build(train=True):
    lm, tok = load(str(BACKBONE))
    linear_to_lora_layers(lm, 16, {"rank": 8, "dropout": 0.0, "scale": 10.0})
    rm = RewardModel(lm, lm.language_model.model.embed_tokens.weight.shape[1])
    rm.freeze()
    for _, m in rm.named_modules():
        if "lora" in type(m).__name__.lower():
            m.unfreeze(keys=["lora_a", "lora_b"], strict=False)
    rm.head.unfreeze()
    if (RUN / "rm.safetensors").exists() and not train:
        rm.load_weights(str(RUN / "rm.safetensors"), strict=False)
    rm.train() if train else rm.eval()
    return rm, tok


def encode(tok, abstract, answer):
    ids = tok.apply_chat_template([{"role": "user", "content": user_prompt(abstract)},
                                   {"role": "assistant", "content": answer}], tokenize=True, enable_thinking=False)
    ids = ids["input_ids"] if isinstance(ids, dict) else list(ids)
    end = len(ids) - 1 - ids[::-1].index(IM_END)
    return ids[:end + 1][-MAX_LEN:]


def batch(seqs):
    L = max(map(len, seqs))
    x = mx.array([s + [0] * (L - len(s)) for s in seqs])  # right pad: causal, so the last real token is unaffected
    return x, mx.array([len(s) - 1 for s in seqs])


def score(rm, tok, items, bs=8):
    """items: list of (abstract, answer) -> list of float rewards."""
    out = []
    for s in range(0, len(items), bs):
        x, last = batch([encode(tok, a, y) for a, y in items[s:s + bs]])
        r = rm(x, last); mx.eval(r); out += r.tolist()
    return out
