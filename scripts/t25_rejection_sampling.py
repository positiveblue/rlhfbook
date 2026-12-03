"""Rejection sampling, as in the book (Ch. 9): sample, score, keep the best, fine-tune on the keepers.

Same budget and signal as the gated RLHF run, so the only difference is the optimiser:
- prompts: the first 400 prompts of the RLHF training set (data/t11/train.jsonl; RLHF ran 400 steps x 1 prompt)
- 8 samples per prompt from SFT-40 with the GRPO training sampler (temp 1, top-k 20, top-p 0.95), 160 tokens
- reward: RM - 3 if the rule checker fails (the gated RLHF reward)
- keep the best of 8 per prompt -> 400 SFT examples; 1 epoch (100 iters, batch 4, lr 1e-4) from the SFT-40 adapter
Then the standard eval (evalkit). -> runs/t25_rs, reports/t25_rejection_sampling.md / .json

python t25_rejection_sampling.py sample | train | eval | all
"""

import json
import subprocess
import sys

from shared.common import BASE_MODEL, ROOT, write_report

N_PROMPTS, G, MAXTOK = 400, 8, 160
RUN = ROOT / "runs/t25_rs"
D = ROOT / "data/t25"
SAMPLES = RUN / "samples.json"
SFT = ROOT / "runs/t05_sft_40"
mode = sys.argv[1] if len(sys.argv) > 1 else "all"


def sample():
    from shared.safety import guard
    guard()
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler
    rows = [json.loads(l) for l in (ROOT / "data/t11/train.jsonl").read_text().splitlines()][:N_PROMPTS]
    model, tok = load(BASE_MODEL, adapter_path=str(SFT))
    sampler = make_sampler(temp=1.0, top_p=0.95, top_k=20)
    out = json.loads(SAMPLES.read_text()) if SAMPLES.exists() else []
    for s in range(len(out), len(rows), 4):  # 4 prompts x 8 samples per batch; resumable
        chunk = rows[s:s + 4]
        texts = batch_generate(model, tok, [tok.encode(r["prompt"]) for r in chunk for _ in range(G)],
                               max_tokens=MAXTOK, sampler=sampler).texts
        out += [{"key": r["type"], "abstract": r["answer"], "samples": texts[i * G:(i + 1) * G]} for i, r in enumerate(chunk)]
        if len(out) % 40 == 0:
            SAMPLES.write_text(json.dumps(out)); print(f"sampled {len(out)}/{len(rows)}", flush=True)
    SAMPLES.write_text(json.dumps(out))


def score_and_pick():
    from shared.evalkit import rm_scores
    from shared.task import check, user_prompt
    out = json.loads(SAMPLES.read_text())
    flat = rm_scores([(r["abstract"], t) for r in out for t in r["samples"]])
    for i, r in enumerate(out):
        r["rm"] = flat[i * G:(i + 1) * G]
        r["pass"] = [bool(check(t, r["abstract"], r["key"])["pass"]) for t in r["samples"]]
        r["reward"] = [s - (0 if p else 3) for s, p in zip(r["rm"], r["pass"])]
        r["pick"] = max(range(G), key=lambda j: r["reward"][j])
    SAMPLES.write_text(json.dumps(out))
    rows = [{"messages": [{"role": "user", "content": user_prompt(r["abstract"])},
                          {"role": "assistant", "content": r["samples"][r["pick"]].strip()}]} for r in out]
    D.mkdir(parents=True, exist_ok=True)
    (D / "train.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows[:-16]))
    (D / "valid.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows[-16:]))
    return out


def train():
    cmd = [sys.executable, str(ROOT / "scripts/lora_train.py"), "--model", BASE_MODEL, "--train", "--train-type", "lora",
           "--num-layers", "16", "--train-mode", "sft", "--data", str(D), "--iters", "100", "--batch-size", "4",
           "--learning-rate", "1e-4", "--mask-prompt", "--steps-per-report", "10", "--steps-per-eval", "50",
           "--val-batches", "4", "--max-seq-length", "1024", "--save-every", "1000", "--seed", "0",
           "--resume-adapter-file", str(SFT / "adapters.safetensors"), "--adapter-path", str(RUN)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, cwd=ROOT / "scripts")
    (RUN / "log.txt").write_text(p.stdout + p.stderr)
    if p.returncode:
        sys.exit("training failed, see " + str(RUN / "log.txt"))


def evaluate():
    from shared.evalkit import evaluate_adapter, scoreboard_md
    out = json.loads(SAMPLES.read_text())
    stats = {"prompts": len(out), "samples_per_prompt": G,
             "mean_reward_all": sum(sum(r["reward"]) for r in out) / (len(out) * G),
             "mean_reward_picked": sum(r["reward"][r["pick"]] for r in out) / len(out),
             "pass_all": sum(sum(r["pass"]) for r in out) / (len(out) * G),
             "pass_picked": sum(r["pass"][r["pick"]] for r in out) / len(out)}
    res, samples = evaluate_adapter(RUN)
    md = ["# Test 25 — rejection sampling (best of 8 by RM-gated reward, 400 prompts, then 1 epoch SFT from SFT-40)\n",
          f"Picks: mean reward {stats['mean_reward_picked']:.2f} vs {stats['mean_reward_all']:.2f} for all samples; "
          f"rules pass {stats['pass_picked']:.0%} vs {stats['pass_all']:.0%}.\n", scoreboard_md(res)]
    write_report("t25_rejection_sampling", "\n".join(md), {"result": res, "samples": samples, "data_stats": stats})
    print("\n".join(md))


RUN.mkdir(parents=True, exist_ok=True)
if mode in ("sample", "all"):
    sample()
if mode in ("train", "all"):
    score_and_pick()
    train()
if mode in ("eval", "all"):
    evaluate()
