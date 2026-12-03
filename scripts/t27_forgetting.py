"""Does post-training on our task cost general ability? (book Ch. 15: "SFT memorizes, RL generalizes",
"RL's razor: online RL forgets less").

GSM8K accuracy (first 200 test problems, greedy, 512 tokens, eval_math.py) for: base, SFT-40, rejection
sampling (t25), DPO (DPOP), RLHF RM-gated. None of them saw any math in post-training.
Paired bootstrap of accuracy differences vs base and vs SFT (same problems).
-> runs/t27/<model>.json, reports/t27_forgetting.md / .json
"""

import json
import os
import random
import subprocess
import sys

from shared.common import ROOT, write_report

N = 200
MAXTOK = int(os.environ.get("MAXTOK", "512"))
SUF = "" if MAXTOK == 512 else f"_{MAXTOK}"
MODELS = {"base": None, "SFT-40": "runs/t05_sft_40", "Rejection sampling": "runs/t25_rs",
          "DPO (DPOP)": "runs/t09_dpo_dpop_lr2e-06", "RLHF RM-gated": "runs/t11_rlhf_gated"}
OUT = ROOT / f"runs/t27{SUF}"
OUT.mkdir(parents=True, exist_ok=True)

for name, ad in MODELS.items():
    f = OUT / f"{name.split()[0].lower()}.json"
    if f.exists():
        continue
    cmd = [sys.executable, "eval_math.py"] + ([str(ROOT / ad)] if ad else []) + ["--n", str(N), "--max-tokens", str(MAXTOK), "--out", str(f)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, cwd=ROOT / "scripts")
    if p.returncode:
        sys.exit(f"{name} failed:\n{p.stderr[-2000:]}")
    print(name, json.loads(f.read_text())["summary"], flush=True)

res = {n: json.loads((OUT / f"{n.split()[0].lower()}.json").read_text()) for n in MODELS}
md = [f"# Forgetting: GSM8K accuracy after post-training on paper explanations ({N} problems, greedy, max {MAXTOK} tokens)\n",
      "| model | accuracy | mean length (tokens) | truncated |", "|---|---|---|---|"]
md += [f"| {n} | {r['summary']['accuracy']:.0%} | {r['summary']['mean_len']:.0f} | {r['summary']['truncated']:.0%} |" for n, r in res.items()]
ok = {n: r.get("ok") for n, r in res.items()}
if all(v for v in ok.values()):
    rng = random.Random(0)
    idx = [[rng.randrange(N) for _ in range(N)] for _ in range(5000)]
    md += ["\n| comparison | difference | 95% interval |", "|---|---|---|"]
    for a in MODELS:
        for b in ("base", "SFT-40"):
            if a == b or (b == "SFT-40" and a == "base"):
                continue
            d = [x - y for x, y in zip(ok[a], ok[b])]
            ms = sorted(sum(d[i] for i in ix) / N for ix in idx)
            md.append(f"| {a} − {b} | {sum(d) / N:+.1%} | [{ms[125]:+.1%}, {ms[4875]:+.1%}] |")
write_report(f"t27_forgetting{SUF}", "\n".join(md), {n: r["summary"] for n, r in res.items()} | {"per_problem": ok})
print("\n".join(md))
