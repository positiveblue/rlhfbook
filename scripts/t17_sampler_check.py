"""Sampler mismatch check: GRPO rollouts in mlx-lm-lora sample with top_k=20, top_p=0.95, so the
tail of the distribution is never sampled -> never rewarded or penalised. Compare each model's
answers under pure temp-1 sampling vs the training sampler (4 samples x 60 eval papers each).
-> reports/t17_sampler_check.md / .json
"""

import json
import re

from shared.safety import guard

guard()

import mlx.core as mx  # noqa: E402
from mlx_lm import batch_generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from shared.common import BASE_MODEL, ROOT, load_abstracts, write_report  # noqa: E402
from shared.task import check, user_prompt  # noqa: E402

MODELS = {"SFT-40": "runs/t05_sft_40", "DPO (DPOP)": "runs/t09_dpo_dpop_lr2e-06",
          "GRPO checker β=0": "runs/t08_grpo_b0", "GRPO checker β=0.1": "runs/t08_grpo_b0.1",
          "RLHF RM β=0.1": "runs/t11_rlhf", "RLHF RM-gated β=0.1": "runs/t11_rlhf_gated",
          "RLHF RM β=0.3": "runs/t11_rlhf_rm_b0.3"}
SAMPLERS = {"pure temp 1": dict(temp=1.0), "top-k 20 / top-p 0.95 (training)": dict(temp=1.0, top_p=0.95, top_k=20)}


def salad(t):
    return bool(re.search(r"[぀-ヿ一-鿿؀-ۿ]", t)) or len(t.split()) > 90


splits = json.loads((ROOT / "data/splits.json").read_text())
book = {r["key"]: r for r in load_abstracts()}
ev = [book[k] for k in splits["eval"]]
rep = [r for r in ev for _ in range(4)]
res = {}
for name, ad in MODELS.items():
    if not (ROOT / ad / "adapters.safetensors").exists():
        print("skip", name); continue
    model, tok = load(BASE_MODEL, adapter_path=str(ROOT / ad))
    ids = lambda r: (lambda x: x["input_ids"] if isinstance(x, dict) else list(x))(tok.apply_chat_template(
        [{"role": "user", "content": user_prompt(r["abstract"])}], tokenize=True, add_generation_prompt=True, enable_thinking=False))
    prompts = [ids(r) for r in ev]
    res[name] = {}
    for sn, kw in SAMPLERS.items():
        outs = []
        for s in range(0, len(prompts), 8):
            outs += batch_generate(model, tok, [p for p in prompts[s:s + 8] for _ in range(4)], max_tokens=160,
                                   sampler=make_sampler(**kw)).texts
        cs = [check(o, r["abstract"], r["key"]) for o, r in zip(outs, rep)]
        res[name][sn] = {"pass": sum(c["pass"] for c in cs) / len(cs), "salad": sum(map(salad, outs)) / len(outs),
                         "words": sum(c["words"] for c in cs) / len(cs), "examples": outs[:4]}
        print(name, sn, {k: round(v, 2) for k, v in res[name][sn].items() if k != "examples"}, flush=True)
    del model; mx.clear_cache()

md = ["# Sampler mismatch: pure temp-1 vs the GRPO training sampler (4 samples x 60 eval papers)\n",
      "| model | pass (pure temp 1) | word-salad (pure) | pass (top-k 20 / top-p 0.95) | word-salad (top-k) |", "|---|---|---|---|---|"]
for k, v in res.items():
    a, b = v["pure temp 1"], v["top-k 20 / top-p 0.95 (training)"]
    md.append(f"| {k} | {a['pass']:.0%} | {a['salad']:.0%} | {b['pass']:.0%} | {b['salad']:.0%} |")
write_report("t17_sampler_check", "\n".join(md), res)
print("\n".join(md))
