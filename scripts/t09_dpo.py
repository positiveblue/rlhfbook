"""Test 9: DPO on the same Haiku preferences the reward model learned from (no RM, no RL).

python t09_dpo.py smoke   # 5 iters: memory / speed
python t09_dpo.py train   # 1 epoch from the SFT-40 adapter, reference = fused SFT -> runs/t09_dpo
python t09_dpo.py eval    # shared scoreboard (checker, length, Haiku vs SFT, RM score) -> reports/t09_dpo.md

Pass: Haiku prefers DPO over SFT in >50% of eval papers without the checker pass rate collapsing.
"""

import json
import os
import random
import re
import subprocess
import sys

from shared.common import BASE_MODEL, ROOT, fence, write_report
from shared.task import user_prompt

SFT = ROOT / "runs/t05_sft_40"
SFT_FUSED = ROOT / "models/qwen35-08b-sft40"
D = ROOT / "data/t09"
mode = sys.argv[1]
# run 1 (sigmoid DPO, lr 1e-5) lost the stop token: chosen likelihood fell too (likelihood displacement).
# run 2: DPOP (DPO-Positive, Pal et al. 2024) penalises chosen log-prob falling below the reference.
LOSS = os.environ.get("DPO_LOSS", "sigmoid")
BETA, LR = 0.1, float(os.environ.get("DPO_LR", "1e-5"))
TAG = "" if LOSS == "sigmoid" and LR == 1e-5 else f"_{LOSS}_lr{LR:g}"
RUN = ROOT / ("runs/t09_smoke" if mode == "smoke" else f"runs/t09_dpo{TAG}")


def build_data():
    """Same consistent Haiku labels and the same held-out split as the reward model (test 7)."""
    J = json.loads((ROOT / "runs/rm_judgments.json").read_text())["haiku"]
    rows = []
    for l in (ROOT / "data/pairs_rm.jsonl").read_text().splitlines():
        p = json.loads(l); j = J.get(p["pair_id"])
        if j and j["AB"] and j["AB"] == j["BA"]:
            ch, rj = (p["A"], p["B"]) if j["AB"] == "A" else (p["B"], p["A"])
            rows.append({**p, "chosen": ch, "rejected": rj})
    rows.sort(key=lambda r: r["key"]); random.Random(0).shuffle(rows)
    tr, va = rows[150:], rows[:150]
    D.mkdir(parents=True, exist_ok=True)
    for name, rs in (("train", tr), ("valid", va[:32])):
        (D / f"{name}.jsonl").write_text("".join(json.dumps(
            {"prompt": user_prompt(r["abstract"]), "chosen": r["chosen"], "rejected": r["rejected"]}) + "\n" for r in rs))
    return len(tr)


def train(iters):
    n = build_data()
    iters = iters or n // 2
    RUN.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts/lora_train.py"), "--model", BASE_MODEL, "--train",
           "--train-type", "lora", "--num-layers", "16", "--train-mode", "dpo", "--data", str(D),
           "--resume-adapter-file", str(SFT / "adapters.safetensors"), "--reference-model-path", str(SFT_FUSED),
           "--iters", str(iters), "--batch-size", "2", "--learning-rate", str(LR), "--beta", str(BETA), "--dpo-cpo-loss-type", LOSS,
           "--max-seq-length", "1024", "--steps-per-report", "10", "--steps-per-eval", "100",
           "--val-batches", "8", "--save-every", "100", "--seed", "0", "--adapter-path", str(RUN)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=max(600, iters * 30), cwd=ROOT / "scripts")
        log, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        log, rc = (e.stdout or b"").decode() + (e.stderr or b"").decode() + "\nTIMEOUT", -1
    (RUN / "log.txt").write_text(log)
    clean = re.sub(r"\x1b\[[0-9;]*m", "", log)
    lines = [l for l in clean.splitlines() if re.search(r"Iter \d+", l) or "Peak mem" in l or "Val loss" in l]
    print("rc", rc); print("\n".join(lines[:6] + ["..."] + lines[-8:]))
    if rc:
        print("\n".join(clean.strip().splitlines()[-15:]))


def evaluate():
    from shared.evalkit import evaluate_adapter, scoreboard_md
    res, samples = evaluate_adapter(RUN)
    clean = re.sub(r"\x1b\[[0-9;]*m", "", (RUN / "log.txt").read_text())
    log_lines = [l.strip() for l in clean.splitlines() if re.search(r"^Iter \d+", l.strip())]
    ok = res["judge_win_vs_sft"] > 0.5 and res["new"]["sampled"]["pass"] >= res["sft"]["sampled"]["pass"] - 0.1
    md = [f"# Test 9 — DPO ({LOSS}) on Haiku preferences (beta={BETA}, lr {LR}, ref = SFT)\n",
          f"**Verdict: {'PASS' if ok else 'CHECK'}** — Haiku prefers DPO over SFT in {res['judge_win_vs_sft']:.0%} of eval papers; "
          f"sampled checker pass {res['sft']['sampled']['pass']:.0%} → {res['new']['sampled']['pass']:.0%}.\n",
          scoreboard_md(res), "\n## Training log (excerpt)", fence("\n".join(log_lines[:3] + ["..."] + log_lines[-6:]))]
    for s in samples[:4]:
        md.append(f"\n## {s['title']}\nSFT (RM {s['rm_sft']:.2f})\n{fence(s['sft'])}\nDPO (RM {s['rm_new']:.2f}, judge {s['judge']})\n{fence(s['new'])}")
    write_report(f"t09_dpo{TAG}", "\n".join(md), {"result": res, "samples": samples, "beta": BETA, "lr": LR})
    print("\n".join(md[:3]))


if mode == "smoke":
    train(5)
elif mode == "train":
    train(None)
else:
    evaluate()
