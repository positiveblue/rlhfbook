"""Section 5 chart: over-optimisation — proxy reward vs an independent judge across training.

For each checkpoint of a GRPO run (every 50 steps), the shared scoreboard: checker pass, RM score,
KL from SFT, Haiku win rate vs SFT. Plot proxy (what was optimised) and Haiku against KL / steps.
python t16_overopt.py runs/t08_grpo_b0 runs/t11_rlhf ...   (resumable; step 0 = SFT-40)
-> reports/t16_overopt.md / .json
"""

import json
import sys

from shared.common import ROOT, write_report
from shared.evalkit import evaluate_adapter

OUT = ROOT / "runs/t16_overopt.json"
allres = json.loads(OUT.read_text()) if OUT.exists() else {}

for run in sys.argv[1:]:
    R = ROOT / run
    cks = sorted(R.glob("0*_adapters.safetensors")) + [R / "adapters.safetensors"]
    cur = allres.setdefault(R.name, {})
    if "0" not in cur:
        res, _ = evaluate_adapter(ROOT / "runs/t05_sft_40")
        cur["0"] = res["new"] | {"judge_win_vs_sft": res["judge_win_vs_sft"], "kl_from_sft": res["kl_from_sft"]}
    for ck in cks:
        step = str(int(ck.name.split("_")[0])) if ck.name[0] == "0" else "final"
        if step in cur:
            continue
        d = ROOT / f"runs/_ckpt/{R.name}_{step}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text((R / "adapter_config.json").read_text())
        tgt = d / "adapters.safetensors"
        tgt.unlink(missing_ok=True); tgt.symlink_to(ck.resolve())
        res, _ = evaluate_adapter(d)
        cur[step] = res["new"] | {"judge_win_vs_sft": res["judge_win_vs_sft"], "kl_from_sft": res["kl_from_sft"]}
        OUT.write_text(json.dumps(allres, indent=1))
        print(R.name, step, "pass", round(cur[step]["sampled"]["pass"], 2), "rm", round(cur[step]["rm_mean"], 2),
              "kl", round(cur[step]["kl_from_sft"], 3), "haiku", round(cur[step]["judge_win_vs_sft"], 2), flush=True)
    OUT.write_text(json.dumps(allres, indent=1))

md = ["# Over-optimisation: proxy reward vs Haiku across GRPO checkpoints (60 eval papers)\n"]
for name, cur in allres.items():
    md += [f"## {name}", "| step | checker pass (sampled) | RM score | words | KL from SFT | Haiku vs SFT |", "|---|---|---|---|---|---|"]
    for s in sorted(cur, key=lambda x: 10**9 if x == "final" else int(x)):
        c = cur[s]
        md.append(f"| {s} | {c['sampled']['pass']:.0%} | {c['rm_mean']:.2f} | {c['greedy']['mean_words']:.1f} | "
                  f"{c['kl_from_sft']:.3f} | {c['judge_win_vs_sft']:.0%} |")
write_report("t16_overopt", "\n".join(md), allres)
print("\n".join(md))
