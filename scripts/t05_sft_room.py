"""Test 5: room for RL after SFT.

1. SFT (LoRA, mlx-lm-lora) on the Stage-1 Haiku demos.
2. On the 60 held-out eval abstracts: greedy pass rate, and 8 samples/prompt at temp 1.0.
Pass: sampled constraint pass rate 40–80%, and most 8-sample groups have mixed rewards
(GRPO only learns from groups where samples differ).
"""

import json
import subprocess
import sys

from shared.common import BASE_MODEL, ROOT, fence, load_abstracts, write_report
from shared.task import check, user_prompt

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 120
RUN = ROOT / f"runs/t05_sft_{ITERS}"
D = ROOT / "data/sft_stage1"
G = 8

# 1. data + SFT ---------------------------------------------------------------------------
demos = [json.loads(l) for l in (ROOT / "data/sft_demos_stage1.jsonl").read_text().splitlines()]
demos = [d for d in demos if "demo" in d]
by_key = {r["key"]: r for r in load_abstracts()}
rows = [{"messages": [{"role": "user", "content": user_prompt(by_key[d["key"]]["abstract"])},
                      {"role": "assistant", "content": d["demo"]}]} for d in demos]
D.mkdir(parents=True, exist_ok=True)
(D / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:-12]))
(D / "valid.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[-12:]))

if not (RUN / "adapters.safetensors").exists():
    RUN.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts/lora_train.py"), "--model", BASE_MODEL, "--train",
           "--train-type", "lora", "--num-layers", "16", "--train-mode", "sft", "--data", str(D),
           "--iters", str(ITERS), "--batch-size", "4", "--learning-rate", "1e-4", "--mask-prompt",
           "--steps-per-report", "10", "--steps-per-eval", "40", "--val-batches", "3",
           "--max-seq-length", "1024", "--save-every", "1000", "--seed", "0", "--adapter-path", str(RUN)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, cwd=ROOT / "scripts")
    (RUN / "log.txt").write_text(p.stdout + p.stderr)
    if p.returncode:
        sys.exit("SFT failed, see " + str(RUN / "log.txt"))

# 2. eval ---------------------------------------------------------------------------------
from shared.safety import guard  # noqa: E402

guard()
from mlx_lm import batch_generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

splits = json.loads((ROOT / "data/splits.json").read_text())
ev = [by_key[k] for k in splits["eval"]]
model, tok = load(BASE_MODEL, adapter_path=str(RUN))


def ids(r):
    x = tok.apply_chat_template([{"role": "user", "content": user_prompt(r["abstract"])}],
                                tokenize=True, add_generation_prompt=True, enable_thinking=False)
    return x["input_ids"] if isinstance(x, dict) else list(x)


prompts = [ids(r) for r in ev]
greedy = batch_generate(model, tok, prompts, max_tokens=160, sampler=make_sampler(temp=0.0)).texts
sampled = []
for s in range(0, len(prompts), 4):  # 4 prompts x 8 samples = 32 sequences per batch
    chunk = [p for p in prompts[s:s + 4] for _ in range(G)]
    sampled += batch_generate(model, tok, chunk, max_tokens=160, sampler=make_sampler(temp=1.0)).texts
groups = [sampled[i * G:(i + 1) * G] for i in range(len(ev))]

gchk = [check(o, r["abstract"], r["key"]) for o, r in zip(greedy, ev)]
schk = [[check(o, r["abstract"], r["key"]) for o in g] for g, r in zip(groups, ev)]
flat = [c for g in schk for c in g]
rate = lambda cs, k: sum(c[k] for c in cs) / len(cs)
mixed_pass = sum(0 < sum(c["pass"] for c in g) < G for g in schk) / len(ev)
mixed_frac = sum(len({c["n_constraints"] for c in g}) > 1 for g in schk) / len(ev)
sp = rate(flat, "pass")
verdict = "PASS" if 0.4 <= sp <= 0.8 and mixed_pass >= 0.5 else "FAIL"

summ = {"iters": ITERS, "n_demos": len(rows), "greedy_pass": rate(gchk, "pass"), "sampled_pass": sp,
        "mixed_groups_binary": mixed_pass, "mixed_groups_fractional": mixed_frac,
        **{f"sampled_{k}": rate(flat, k) for k in ("format_ok", "bullets_ok", "method_ok", "words_ok")},
        "sampled_mean_words": sum(c["words"] for c in flat) / len(flat)}
hist = {n: sum(sum(c["pass"] for c in g) == n for g in schk) for n in range(G + 1)}

md = [f"# Test 5 — room for RL after SFT ({len(rows)} Haiku demos, {ITERS} iters)\n",
      f"**Verdict: {verdict}** — sampled pass {sp:.0%} (target 40–80%), groups with mixed pass/fail "
      f"{mixed_pass:.0%} (target: most).\n",
      "| metric | value |", "|---|---|"] + [f"| {k} | {v:.2f} |" if isinstance(v, float) else f"| {k} | {v} |" for k, v in summ.items()]
md += ["\nPasses per 8-sample group (histogram): " + ", ".join(f"{n}/8: {c}" for n, c in hist.items()), ""]
for k in splits["showcase"][:4]:
    i = splits["eval"].index(k)
    md.append(f"## {ev[i]['title']}\ngreedy {gchk[i]}\n{fence(greedy[i])}\nsample 0\n{fence(groups[i][0])}\n")
write_report(f"t05_sft_room_{ITERS}", "\n".join(md), {
    "summary": summ, "hist": hist,
    "samples": [{"key": r["key"], "greedy": g, "group": grp} for r, g, grp in zip(ev, greedy, groups)]})
print(json.dumps(summ, indent=1))
