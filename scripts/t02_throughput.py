"""Test 2: M3 throughput.

(a) batched generation tokens/s at several batch sizes (task prompts, chat template)
(b) one LoRA forward+backward over a GRPO-sized batch (prompts x 8 completions)
=> estimated seconds per GRPO step and steps per 8h night.
Pass: a useful GRPO run (~200-300 steps) fits overnight.
"""

from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

from shared.common import BASE_MODEL, Timer, load_abstracts, write_report
from shared.task import user_prompt

from shared.safety import guard
guard()
GEN_TOKENS = 128
GROUP = 8
model, tok = load(BASE_MODEL)
rows = load_abstracts()
prompt = lambda r: tok.apply_chat_template([{"role": "user", "content": user_prompt(r["abstract"])}],
                                           tokenize=True, add_generation_prompt=True, enable_thinking=False)
prompt_ids = [list(prompt(r)) if not isinstance(prompt(r), dict) else prompt(r)["input_ids"] for r in rows[:64]]
mean_prompt_len = sum(map(len, prompt_ids)) / len(prompt_ids)

# (a) generation
sampler = make_sampler(temp=1.0)
gen = []
batch_generate(model, tok, prompt_ids[:2], max_tokens=8, sampler=sampler)  # warmup
for bs in (1, 8, 32, 64):
    ids = [prompt_ids[i % len(prompt_ids)] for i in range(bs)]
    with Timer() as t:
        r = batch_generate(model, tok, ids, max_tokens=GEN_TOKENS, sampler=sampler)
    s = r.stats
    gen.append({"batch": bs, "wall_s": t.s, "gen_tokens": s.generation_tokens,
                "gen_tps": s.generation_tokens / t.s, "peak_gb": s.peak_memory})
    print(gen[-1])

# (b) training cost comes from probe_train_step.py (each size in its own capped process).
# Peak memory grows ~1.6 GB per 512-token sequence (full-vocab logits), so GRPO steps
# must be micro-batched (4 seqs ~ 9 GB). Time scales ~linearly with tokens.
import json
from shared.common import ROOT
probe = [p for p in json.loads((ROOT / "runs/probe_train_step.json").read_text()) if "step_s" in p]
best_mb = max((p for p in probe if p["peak_gb"] < 10), key=lambda p: p["n"] * p["L"])
s_per_token = best_mb["step_s"] / (best_mb["n"] * best_mb["L"])
L = int(mean_prompt_len + GEN_TOKENS)
train = []
for prompts_per_step in (2, 4, 8):
    n_seq = prompts_per_step * GROUP
    train.append({"prompts": prompts_per_step, "seqs": n_seq, "seq_len": L,
                  "fwd_bwd_s": n_seq * L * s_per_token, "peak_gb": best_mb["peak_gb"]})

g64 = {g["batch"]: g for g in gen}
rows_md = []
for t in train:
    bs = t["seqs"]
    gen_s = g64.get(bs, g64[64])["wall_s"] * (1 if bs in g64 else bs / 64)
    # policy + reference logprob forward passes ~ 1x fwd_bwd extra (conservative)
    step_s = gen_s + 1.3 * t["fwd_bwd_s"]  # + ~0.3x for reference/old-policy logprob forwards
    t.update(gen_s=gen_s, step_s=step_s, steps_per_8h=int(8 * 3600 / step_s))
    rows_md.append(f"| {t['prompts']}×{GROUP}={bs} | {gen_s:.1f} | {t['fwd_bwd_s']:.1f} | {step_s:.1f} | {t['steps_per_8h']} | {t['peak_gb']:.1f} |")

best = max(train, key=lambda t: t["steps_per_8h"] * t["prompts"])
verdict = "PASS" if any(t["steps_per_8h"] >= 300 and t["prompts"] >= 4 for t in train) else "CHECK"
md = f"""# Test 2 — M3 throughput ({BASE_MODEL}, bf16)

**Verdict: {verdict}** — target: ≥300 GRPO steps of ≥4 prompts × {GROUP} samples overnight (8h).

Mean prompt length: {mean_prompt_len:.0f} tokens; completions capped at {GEN_TOKENS} tokens.

## Generation
| batch | wall s | gen tokens | tokens/s | peak GB |
|---|---|---|---|---|
""" + "\n".join(f"| {g['batch']} | {g['wall_s']:.1f} | {g['gen_tokens']} | {g['gen_tps']:.0f} | {g['peak_gb']:.1f} |" for g in gen) + f"""

## Estimated GRPO step (generation + 1.3× micro-batched LoRA fwd/bwd, micro-batch 4)
| prompts×samples | gen s | fwd+bwd s | step s | steps / 8h | peak GB |
|---|---|---|---|---|---|
""" + "\n".join(rows_md) + """

Estimate only; test 3 measures real library step times.
"""
write_report("t02_throughput", md, {"generation": gen, "train": train})
