"""Section 2 chart: SFT data scaling — does more demo data keep helping, or plateau?

Pool = the 143 book demos + the Haiku demos on extra_rm abstracts (data/sft_demos_scaling.jsonl),
shuffled once so smaller sets are nested in larger ones; 20 held out for validation loss.
For each size N: SFT from base (same recipe as SFT-40: lr 1e-4, batch 4, ~1.2 epochs), then the
shared scoreboard on the 60 eval papers. -> reports/t13_sft_scaling.md / .json
Resumable: sizes already in runs/t13_scaling.json are skipped.
"""

import json
import math
import random
import subprocess
import sys

from shared.common import BASE_MODEL, ROOT, load_abstracts, write_report
from shared.task import user_prompt

SIZES = [int(x) for x in sys.argv[1:]] or [25, 50, 100, 200, 400, 700]
OUT = ROOT / "runs/t13_scaling.json"

book = {r["key"]: r for r in load_abstracts()}
extra = {r["key"]: r for r in map(json.loads, (ROOT / "data/abstracts_extra.jsonl").read_text().splitlines())}
demos = [json.loads(l) for f in ("sft_demos_stage1.jsonl", "sft_demos_scaling.jsonl")
         for l in (ROOT / "data" / f).read_text().splitlines()]
demos = [d for d in demos if "demo" in d]
rows = [{"messages": [{"role": "user", "content": user_prompt((book.get(d["key"]) or extra[d["key"]])["abstract"])},
                      {"role": "assistant", "content": d["demo"]}]} for d in demos]
random.Random(0).shuffle(rows)
valid, pool = rows[:20], rows[20:]
print(len(pool), "demos in pool", flush=True)
results = json.loads(OUT.read_text()) if OUT.exists() else {}

from shared.evalkit import evaluate_adapter  # noqa: E402

for n in SIZES:
    if str(n) in results or n > len(pool):
        continue
    D, RUN = ROOT / f"data/t13/n{n}", ROOT / f"runs/t13_sft_n{n}"
    D.mkdir(parents=True, exist_ok=True); RUN.mkdir(parents=True, exist_ok=True)
    (D / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool[:n]))
    (D / "valid.jsonl").write_text("".join(json.dumps(r) + "\n" for r in valid))
    iters = max(10, math.ceil(1.2 * n / 4))
    cmd = [sys.executable, str(ROOT / "scripts/lora_train.py"), "--model", BASE_MODEL, "--train", "--train-type", "lora",
           "--num-layers", "16", "--train-mode", "sft", "--data", str(D), "--iters", str(iters), "--batch-size", "4",
           "--learning-rate", "1e-4", "--mask-prompt", "--steps-per-report", "10", "--steps-per-eval", str(iters),
           "--val-batches", "5", "--max-seq-length", "1024", "--save-every", "100000", "--seed", "0", "--adapter-path", str(RUN)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, cwd=ROOT / "scripts")
    (RUN / "log.txt").write_text(p.stdout + p.stderr)
    if p.returncode:
        sys.exit(f"SFT n={n} failed, see {RUN / 'log.txt'}")
    import re
    vl = re.findall(r"Val loss ([\d.]+)", re.sub(r"\x1b\[[0-9;]*m", "", p.stdout + p.stderr))
    res, samples = evaluate_adapter(RUN)
    results[str(n)] = {"iters": iters, "val_loss": float(vl[-1]) if vl else None, "result": res, "samples": samples[:8]}
    OUT.write_text(json.dumps(results, indent=1))
    print(n, "val", vl[-1:], "pass", res["new"]["sampled"]["pass"], "haiku vs SFT-40", res["judge_win_vs_sft"],
          "rm", res["new"]["rm_mean"], flush=True)

md = ["# SFT data scaling (same recipe, nested demo sets, 60 eval papers)\n",
      "| demos | iters | val loss | checker pass (sampled) | method_ok | words | RM score | Haiku vs SFT-40 | KL from SFT-40 |",
      "|---|---|---|---|---|---|---|---|---|"]
for n in sorted(results, key=int):
    r = results[n]; x = r["result"]
    md.append(f"| {n} | {r['iters']} | {r['val_loss']} | {x['new']['sampled']['pass']:.0%} | {x['new']['sampled']['method_ok']:.0%} | "
              f"{x['new']['greedy']['mean_words']:.1f} | {x['new']['rm_mean']:.2f} | {x['judge_win_vs_sft']:.0%} | {x['kl_from_sft']:.3f} |")
write_report("t13_sft_scaling", "\n".join(md), results)
print("\n".join(md))
