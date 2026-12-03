"""Test 11: RLHF — GRPO against the learned reward model (test 7) with a KL penalty to SFT.

python t11_rlhf.py smoke     # 5 iters: memory (policy + KL reference + RM in one process) / speed
python t11_rlhf.py train N   # N iters from SFT-40 -> runs/t11_rlhf
python t11_rlhf.py eval      # shared scoreboard -> reports/t11_rlhf.md

Prompts: book-train + the extra_rl split (never the RM's own abstracts, never eval).
Watch for: RM score up while Haiku (an independent judge of the same preferences) also prefers it
over SFT = real improvement; RM up but Haiku down = the RM is being over-optimised (Goodhart).
"""

import json
import os
import random
import re
import subprocess
import sys

from shared.common import BASE_MODEL, ROOT, fence, load_abstracts, write_report

SFT = ROOT / "runs/t05_sft_40"
SFT_FUSED = ROOT / "models/qwen35-08b-sft40"
D = ROOT / "data/t11"
mode = sys.argv[1]
# Variants (beta sweep, ablations) via env; defaults = the main RLHF run.
E = os.environ.get
GROUP, LR, MAXTOK, BETA = int(E("GROUP", "8")), float(E("LR", "2e-5")), 160, float(E("BETA", "0.1"))
REWARD = E("REWARD", "rm")            # rm = learned RM; rm_gated = RM - 3 if checker fails; checker = constraint checker
ADV = E("GRPO_ADV", "")                # "" (mean/std), nostd, nobaseline
LOSS = E("GRPO_LOSS", "grpo")          # grpo | dr_grpo
TAG = E("TAG", "")
RUN = ROOT / ("runs/t11_smoke" if mode == "smoke" else f"runs/t11_rlhf{TAG}")
REPORT = f"t11_rlhf{TAG}"


def build_data():
    from transformers import AutoTokenizer
    from shared.task import user_prompt
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    splits = json.loads((ROOT / "data/splits.json").read_text())
    book = {r["key"]: r for r in load_abstracts()}
    extra = {r["key"]: r for r in map(json.loads, (ROOT / "data/abstracts_extra.jsonl").read_text().splitlines())}
    rows = [book[k] for k in splits["train"]] + [extra[k] for k in splits["extra_rl"]]
    random.Random(0).shuffle(rows)
    data = [{"prompt": tok.apply_chat_template([{"role": "user", "content": user_prompt(r["abstract"])}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False),
             "answer": r["abstract"], "type": r["key"]} for r in rows]
    D.mkdir(parents=True, exist_ok=True)
    (D / "train.jsonl").write_text("".join(json.dumps(d) + "\n" for d in data[:-8]))
    (D / "valid.jsonl").write_text("".join(json.dumps(d) + "\n" for d in data[-8:]))


def parse_log(log):
    clean = re.sub(r"\x1b\[[0-9;]*m", "", log)
    curve = []
    for blk in re.split(r"\n=+\n(?=Iter \d+:\n)", clean):
        m = re.match(r"Iter (\d+):\n", blk)
        r = re.search(r"Total Rewards:\s+μ=(-?[\d.]+)", blk)
        if m and r:
            g = lambda pat: (lambda x: float(x.group(1)) if x else None)(re.search(pat, blk))
            curve.append({"iter": int(m.group(1)), "reward": float(r.group(1)), "kl": g(r"KL Divergence: ([\d.e-]+)"),
                          "avg_tokens": g(r"Avg tokens: ([\d.]+)"), "mem_gb": g(r"Memory: ([\d.]+)GB")})
    return curve


def train(iters):
    build_data()
    RUN.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts/lora_train.py"), "--model", BASE_MODEL, "--train",
           "--train-type", "lora", "--num-layers", "16", "--train-mode", "grpo", "--data", str(D),
           "--resume-adapter-file", str(SFT / "adapters.safetensors"), "--reference-model-path", str(SFT_FUSED),
           "--iters", str(iters), "--batch-size", "1", "--group-size", str(GROUP),
           "--learning-rate", str(LR), "--beta", str(BETA), "--temperature", "1.0",
           "--max-completion-length", str(MAXTOK), "--max-seq-length", "1024",
           "--reward-functions-file", str(ROOT / ("scripts/shared/rewards_mlxlora.py" if REWARD == "checker" else "scripts/shared/rewards_rm_mlxlora.py")),
           "--reward-functions", {"rm": "rm_score", "rm_gated": "rm_gated", "checker": "task_constraints"}[REWARD], "--grpo-loss-type", LOSS,
           "--steps-per-report", "5", "--steps-per-eval", "100000", "--val-batches", "1",
           "--save-every", "50", "--seed", "0", "--adapter-path", str(RUN)]
    (RUN / "trace.jsonl").unlink(missing_ok=True)
    (RUN / "run_config.json").write_text(json.dumps({"group": GROUP, "lr": LR, "beta": BETA, "reward": REWARD, "adv": ADV or "mean_std",
                                                "loss": LOSS, "iters": iters}, indent=1))
    env = {**os.environ, "GRPO_PRETEMPLATED": "1", "GRPO_TRACE": str(RUN / "trace.jsonl")}
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=max(600, iters * 40), cwd=ROOT / "scripts", env=env)
        log, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        log, rc = (e.stdout or b"").decode() + (e.stderr or b"").decode() + "\nTIMEOUT", -1
    (RUN / "log.txt").write_text(log)
    curve = parse_log(log)
    (RUN / "curve.json").write_text(json.dumps(curve, indent=1))
    print("rc", rc, "| points", len(curve))
    for c in curve[:: max(1, len(curve) // 10)] + curve[-1:]:
        print(c)
    if rc:
        print("\n".join(log.strip().splitlines()[-15:]))


def evaluate():
    from shared.evalkit import evaluate_adapter, scoreboard_md
    res, samples = evaluate_adapter(RUN)
    curve = json.loads((RUN / "curve.json").read_text())
    md = [f"# Test 11 — GRPO, reward={REWARD}, beta={BETA}, group={GROUP}, adv={ADV or 'mean/std'}, loss={LOSS} (KL ref = SFT)\n",
          f"Train reward {curve[0]['reward']:.2f} → {curve[-1]['reward']:.2f} over {curve[-1]['iter']} iters; "
          f"Haiku prefers it over SFT in {res['judge_win_vs_sft']:.0%} of eval papers.\n",
          scoreboard_md(res), "\n## Training curve\n| iter | RM reward | KL | avg tokens |\n|---|---|---|---|"]
    md += [f"| {c['iter']} | {c['reward']:.2f} | {c['kl']:.3f} | {c['avg_tokens']} |" for c in curve[::4] + curve[-1:]]
    for s in samples[:4]:
        md.append(f"\n## {s['title']}\nSFT (RM {s['rm_sft']:.2f})\n{fence(s['sft'])}\nRLHF (RM {s['rm_new']:.2f}, judge {s['judge']})\n{fence(s['new'])}")
    write_report(REPORT, "\n".join(md), {"result": res, "samples": samples, "curve": curve, "config": json.loads((RUN / "run_config.json").read_text())})
    print("\n".join(md[:3]))


if mode == "smoke":
    train(5)
elif mode == "train":
    train(int(sys.argv[2]))
else:
    evaluate()
