"""Test 3: tiny SFT, DPO and GRPO runs with LoRA in mlx-lm-lora all finish.

Data is throwaway (library plumbing only): SFT/DPO "demos" are built by a template
from the abstract (first sentences + an acronym as the method); DPO rejected =
the base model's rambling output from test 4. Real data comes in Stage 1.
Each run is a separate guarded process (scripts/lora_train.py) with a timeout.
"""

import json
import re
import subprocess
import sys
import time

from shared.common import ROOT, BASE_MODEL, load_abstracts, write_report
from shared.task import check, user_prompt

D = ROOT / "data/t03"
RUNS = ROOT / "runs/t03"


def template_demo(abstract):
    sents = re.split(r"(?<=[.!?])\s+", abstract)
    acr = re.findall(r"\b[A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9-]*\b", abstract)
    method = acr[0] if acr else " ".join(abstract.split()[:2])
    bullets, words = [], 3
    for s in sents[:3]:
        s = " ".join(s.split()[:16]).rstrip(",;:")
        if words + len(s.split()) + 1 > 58:
            break
        bullets.append(f"- {s}"); words += len(s.split()) + 1
    return "\n".join(bullets) + f"\nKey method: {method}"


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


rows = load_abstracts()
base_outs = {s["id"]: s["raw"] for s in json.loads((ROOT / "reports/t04_base_model.json").read_text())["samples"]}
demos = [(r, template_demo(r["abstract"])) for r in rows[:80]]
demos = [(r, d) for r, d in demos if check(d, r["abstract"])["pass"]]
print(f"{len(demos)} template demos pass the checker")

sft = [{"messages": [{"role": "user", "content": user_prompt(r["abstract"])},
                     {"role": "assistant", "content": d}]} for r, d in demos]
write(D / "sft/train.jsonl", sft[:-8]); write(D / "sft/valid.jsonl", sft[-8:])

ramble = list(base_outs.values())
dpo = [{"prompt": user_prompt(r["abstract"]), "chosen": d, "rejected": ramble[i % len(ramble)]}
       for i, (r, d) in enumerate(demos)]
write(D / "dpo/train.jsonl", dpo[:-8]); write(D / "dpo/valid.jsonl", dpo[-8:])

grpo = [{"prompt": user_prompt(r["abstract"]), "answer": r["abstract"]} for r in rows[80:140]]
write(D / "grpo/train.jsonl", grpo[:-8]); write(D / "grpo/valid.jsonl", grpo[-8:])

common = ["--model", BASE_MODEL, "--train", "--train-type", "lora", "--num-layers", "16",
          "--batch-size", "1", "--steps-per-report", "5", "--steps-per-eval", "1000",
          "--val-batches", "2", "--max-seq-length", "1024", "--seed", "0"]
RUN_SPECS = {
    "sft": ["--train-mode", "sft", "--data", str(D / "sft"), "--iters", "30",
            "--learning-rate", "1e-4", "--mask-prompt"],
    "dpo": ["--train-mode", "dpo", "--data", str(D / "dpo"), "--iters", "20",
            "--learning-rate", "5e-6", "--beta", "0.1"],
    "grpo": ["--train-mode", "grpo", "--data", str(D / "grpo"), "--iters", "10",
             "--learning-rate", "1e-6", "--group-size", "4", "--max-completion-length", "128",
             "--temperature", "1.0", "--beta", "0.04",
             "--reward-functions-file", str(ROOT / "scripts/shared/rewards_mlxlora.py"),
             "--reward-functions", "task_constraints"],
}

results = {}
for name, spec in RUN_SPECS.items():
    if len(sys.argv) > 1 and name not in sys.argv[1:]:
        continue
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts/lora_train.py"), *common, *spec, "--adapter-path", str(out)]
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=ROOT / "scripts")
        log, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        log, rc = (e.stdout or b"").decode() + "\nTIMEOUT", -1
    secs = time.perf_counter() - t
    (out / "log.txt").write_text(log)
    clean = re.sub(r"\x1b\[[0-9;]*m", "", log)
    iters = [l for l in clean.splitlines() if re.search(r"\bIter \d+", l)]
    results[name] = {"rc": rc, "wall_s": round(secs, 1),
                     "adapter": (out / "adapters.safetensors").exists(),
                     "iter_lines": iters[:3] + iters[-2:],
                     "tail": clean.strip().splitlines()[-6:]}
    print(name, rc, f"{secs:.0f}s", "adapter" if results[name]["adapter"] else "NO ADAPTER", flush=True)

ok = all(r["rc"] == 0 and r["adapter"] for r in results.values())
md = [f"# Test 3 — library check (mlx-lm-lora, {BASE_MODEL}, LoRA)\n",
      f"**Verdict: {'PASS' if ok else 'FAIL'}** — all runs finish and save an adapter.\n",
      "Throwaway data (template demos, base-model rambles as rejected). Plumbing only.\n"]
for n, r in results.items():
    md.append(f"## {n.upper()} — rc={r['rc']}, {r['wall_s']}s, adapter={'yes' if r['adapter'] else 'no'}\n")
    md.append("```\n" + "\n".join(r["iter_lines"] or r["tail"]) + "\n```\n")
prev = ROOT / "reports/t03_libraries.json"
if prev.exists() and len(sys.argv) > 1:
    results = {**json.loads(prev.read_text()), **results}
write_report("t03_libraries", "\n".join(md), results)
