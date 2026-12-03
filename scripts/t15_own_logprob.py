"""Section 2 chart: log-prob of the model's OWN answers that Haiku rejected vs chose.

The 150 held-out RM pairs: both answers were sampled from SFT-40; Haiku chose one. For each model
we compute mean per-token log-prob of the chosen and of the rejected answers.
Expectation: more SFT (SFT-120, SFT on 700 demos) leaves the rejected answers about as likely
(SFT has no negative signal); DPO / RL push rejected down relative to chosen.
python t15_own_logprob.py [name=adapter_dir ...]   (defaults below; missing dirs skipped)
-> reports/t15_own_logprob.md / .json
"""

import json
import random
import sys

from shared.safety import guard

guard()

import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402

from shared.common import BASE_MODEL, ROOT, write_report  # noqa: E402
from shared.lp import response_logprobs  # noqa: E402

MODELS = {"base": None, "SFT-40": "runs/t05_sft_40", "SFT-120 (more steps)": "runs/t05_sft_120",
          "SFT-700 demos": "runs/t13_sft_n700", "DPO (DPOP)": "runs/t09_dpo_dpop_lr2e-06",
          "RLHF (GRPO+RM)": "runs/t11_rlhf", "GRPO checker β=0": "runs/t08_grpo_b0"}
for a in sys.argv[1:]:
    k, v = a.split("=", 1); MODELS[k] = v

J = json.loads((ROOT / "runs/rm_judgments.json").read_text())["haiku"]
rows = []
for l in (ROOT / "data/pairs_rm.jsonl").read_text().splitlines():
    p = json.loads(l); j = J.get(p["pair_id"])
    if j and j["AB"] and j["AB"] == j["BA"]:
        rows.append({**p, "chosen": p[j["AB"]], "rejected": p["B" if j["AB"] == "A" else "A"]})
rows.sort(key=lambda r: r["key"]); random.Random(0).shuffle(rows)
val = rows[:150]  # same held-out split as the RM and DPO (never trained on)

res = {}
for name, ad in MODELS.items():
    if ad and not (ROOT / ad / "adapters.safetensors").exists():
        print("skip", name); continue
    model, tok = load(BASE_MODEL, adapter_path=str(ROOT / ad) if ad else None)
    lc = response_logprobs(model, tok, [(r["abstract"], r["chosen"]) for r in val])
    lr = response_logprobs(model, tok, [(r["abstract"], r["rejected"]) for r in val])
    res[name] = {"chosen": sum(a for a, _ in lc) / sum(n for _, n in lc), "rejected": sum(a for a, _ in lr) / sum(n for _, n in lr),
                 "per_pair": [{"chosen": a / n, "rejected": b / m} for (a, n), (b, m) in zip(lc, lr)]}
    res[name]["gap"] = res[name]["chosen"] - res[name]["rejected"]
    print(name, {k: round(v, 3) for k, v in res[name].items() if k != "per_pair"}, flush=True)
    del model; mx.clear_cache()

md = ["# Log-prob of the model's own answers (150 held-out pairs, Haiku-chosen vs rejected)\n",
      "| model | chosen (mean log-prob/token) | rejected | gap (chosen − rejected) |", "|---|---|---|---|"]
md += [f"| {k} | {v['chosen']:.3f} | {v['rejected']:.3f} | {v['gap']:.3f} |" for k, v in res.items()]
write_report("t15_own_logprob", "\n".join(md), res)
print("\n".join(md))
