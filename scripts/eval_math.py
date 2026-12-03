"""Evaluate GSM8K accuracy + response length for the base model or a LoRA adapter.

python eval_math.py [adapter_path] [--n 100] [--max-tokens 512]
"""

import argparse
import json

from shared.safety import guard

guard()

from datasets import load_dataset  # noqa: E402
from mlx_lm import batch_generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from shared.common import BASE_MODEL  # noqa: E402
from shared.math_task import correct, gold, user_prompt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("adapter", nargs="?")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--max-tokens", type=int, default=512)
ap.add_argument("--out")
a = ap.parse_args()

ds = load_dataset("openai/gsm8k", "main", split="test").select(range(a.n))
model, tok = load(BASE_MODEL, adapter_path=a.adapter)
ids = [tok.apply_chat_template([{"role": "user", "content": user_prompt(r["question"])}],
                               tokenize=True, add_generation_prompt=True, enable_thinking=False) for r in ds]
ids = [i["input_ids"] if isinstance(i, dict) else list(i) for i in ids]
outs = []
for s in range(0, len(ids), 32):
    r = batch_generate(model, tok, ids[s:s + 32], max_tokens=a.max_tokens, sampler=make_sampler(temp=0.0),
                       return_token_ids=True)
    outs += list(zip(r.texts, r.token_ids))
res = [{"q": d["question"], "gold": gold(d["answer"]), "out": t, "len": len(tid), "ok": correct(t, gold(d["answer"])),
        "truncated": len(tid) >= a.max_tokens} for d, (t, tid) in zip(ds, outs)]
summary = {"adapter": a.adapter, "n": a.n, "accuracy": sum(r["ok"] for r in res) / a.n,
           "mean_len": sum(r["len"] for r in res) / a.n, "truncated": sum(r["truncated"] for r in res) / a.n}
print("SUMMARY " + json.dumps(summary))
if a.out:
    open(a.out, "w").write(json.dumps({"summary": summary, "samples": res[:10], "ok": [int(r["ok"]) for r in res]}, indent=1))
