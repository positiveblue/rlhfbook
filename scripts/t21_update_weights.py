"""Update-table data: how much weight each method puts on each sample.

- Best-of-N: weight 1 on the RM's pick, 0 on the rest (test 14, InstructGPT paper, N=16).
- GRPO: advantage per rollout = (r - group mean) / std (can be negative), from the gated RLHF trace;
  plus the same stats for the no-std / no-baseline ablations if their traces exist.
- DPO: implicit reward r̂(y) = β·(log π(y) − log π_SFT(y)); per-pair gradient weight σ(r̂_rejected − r̂_chosen)
  (the sigmoid-DPO part; DPOP adds a penalty when the chosen log-prob falls below the reference).
  On 150 training pairs and the 150 held-out pairs. Also the chosen−rejected log-prob gap on TRAINING pairs
  (test 15 only looked at held-out pairs).
-> reports/t21_update_weights.md / .json
"""

import json
import math
import random
import statistics as st

from shared.safety import guard

guard()

import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402

from shared.common import BASE_MODEL, ROOT, fence, write_report  # noqa: E402
from shared.lp import response_logprobs  # noqa: E402

BETA = 0.1
out, md = {}, ["# How much each method weights each sample\n"]

# --- Best-of-N
s = next(x for x in json.loads((ROOT / "reports/t14_best_of_n.json").read_text())["samples"] if x["key"] == "ouyang2022training")
best = max(range(16), key=lambda j: s["rm"][j])
out["best_of_n"] = [{"rm": r, "weight": int(j == best), "text": t} for j, (r, t) in enumerate(zip(s["rm"], s["samples"]))]
md += ["## Best-of-16 (InstructGPT paper): weight 1 on the RM's pick, 0 elsewhere", "| sample | RM | weight |", "|---|---|---|"]
md += [f"| {j} | {r['rm']:.2f} | {r['weight']} |" for j, r in sorted(enumerate(out["best_of_n"]), key=lambda x: -x[1]["rm"])]

# --- GRPO
out["grpo"] = {}
for run in ("t11_rlhf_gated", "t11_rlhf_gated_nostd", "t11_rlhf_gated_nobaseline"):
    tr = ROOT / f"runs/{run}/trace.jsonl"
    if not tr.exists():
        continue
    rows = [json.loads(l) for l in tr.read_text().splitlines()]
    adv = [a for r in rows for a in r["advantages"]]
    ex = max(rows[150:250] or rows, key=lambda r: st.pstdev(r["rewards"]))  # a mid-training step with spread
    out["grpo"][run] = {"frac_negative": sum(a < 0 for a in adv) / len(adv), "mean_abs": sum(map(abs, adv)) / len(adv),
                        "max_abs": max(map(abs, adv)), "example_step": ex["step"],
                        "example": [{"reward": r, "advantage": a, "text": t} for t, r, a in zip(ex["texts"], ex["rewards"], ex["advantages"])]}
g = out["grpo"].get("t11_rlhf_gated")
if g:
    md += [f"\n## GRPO advantages (gated RLHF), example step {g['example_step']}: weights can be negative",
           "| rollout | RM-gated reward | advantage (weight) | start of answer |", "|---|---|---|---|"]
    md += [f"| {i} | {e['reward']:.2f} | {e['advantage']:+.2f} | {e['text'][:70].replace(chr(10), ' / ')} |"
           for i, e in sorted(enumerate(g["example"]), key=lambda x: -x[1]["advantage"])]
md += ["\n| run | share of negative weights | mean abs weight | max abs weight |", "|---|---|---|---|"]
md += [f"| {k} | {v['frac_negative']:.0%} | {v['mean_abs']:.2f} | {v['max_abs']:.2f} |" for k, v in out["grpo"].items()]

# --- DPO implicit weights
tr_pairs = [json.loads(l) for l in (ROOT / "data/t09/train.jsonl").read_text().splitlines()]
random.Random(0).shuffle(tr_pairs)
tr_pairs = [{"abstract": p["prompt"].split("Abstract:\n", 1)[1], "chosen": p["chosen"], "rejected": p["rejected"]} for p in tr_pairs[:150]]
J = json.loads((ROOT / "runs/rm_judgments.json").read_text())["haiku"]
val = []
for l in (ROOT / "data/pairs_rm.jsonl").read_text().splitlines():
    p = json.loads(l); j = J.get(p["pair_id"])
    if j and j["AB"] and j["AB"] == j["BA"]:
        val.append({**p, "chosen": p[j["AB"]], "rejected": p["B" if j["AB"] == "A" else "A"]})
val.sort(key=lambda r: r["key"]); random.Random(0).shuffle(val); val = val[:150]


def lps(model, tok, pairs):
    c = response_logprobs(model, tok, [(p["abstract"], p["chosen"]) for p in pairs])
    r = response_logprobs(model, tok, [(p["abstract"], p["rejected"]) for p in pairs])
    return c, r


LP = {}
for name, path, ad in (("dpo", BASE_MODEL, ROOT / "runs/t09_dpo_dpop_lr2e-06"), ("sft", str(ROOT / "models/qwen35-08b-sft40"), None)):
    model, tok = load(path, adapter_path=str(ad) if ad else None)
    LP[name] = {"train": lps(model, tok, tr_pairs), "val": lps(model, tok, val)}
    del model; mx.clear_cache()

sig = lambda x: 1 / (1 + math.exp(-x))
out["dpo"] = {}
md += ["\n## DPO implicit per-pair weight σ(r̂_rejected − r̂_chosen), r̂ = β·log(π/π_SFT), β = 0.1",
       "| pairs | mean weight | share with weight > 0.5 (model still prefers rejected) | margin r̂_c − r̂_r | "
       "log-prob gap chosen − rejected: SFT → DPO (per token) |", "|---|---|---|---|---|"]
for split, pairs in (("train", tr_pairs), ("val", val)):
    (dc, dr), (sc, sr) = LP["dpo"][split], LP["sft"][split]
    margin = [BETA * ((a[0] - b[0]) - (c[0] - d[0])) for a, b, c, d in zip(dc, sc, dr, sr)]
    w = [sig(-m) for m in margin]
    gap = lambda C, R: sum(a[0] / a[1] - b[0] / b[1] for a, b in zip(C, R)) / len(C)
    out["dpo"][split] = {"weights": w, "margins": margin, "mean_weight": sum(w) / len(w),
                         "frac_over_half": sum(x > 0.5 for x in w) / len(w), "mean_margin": sum(margin) / len(margin),
                         "gap_sft": gap(sc, sr), "gap_dpo": gap(dc, dr)}
    o = out["dpo"][split]
    md.append(f"| {split} (150) | {o['mean_weight']:.3f} | {o['frac_over_half']:.0%} | {o['mean_margin']:+.3f} | "
              f"{o['gap_sft']:.3f} → {o['gap_dpo']:.3f} |")
md.append("\nAt the start of DPO (π = π_SFT) every pair has weight σ(0) = 0.5; the weight falls as the model learns the pair.")
write_report("t21_update_weights", "\n".join(md), out)
print("\n".join(md))
