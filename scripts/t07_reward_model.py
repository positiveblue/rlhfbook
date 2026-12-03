"""Test 7: train a Bradley-Terry reward model on Haiku's preference labels (RLAIF), then check it.

python t07_reward_model.py smoke    # 10 steps: memory / speed check
python t07_reward_model.py train    # 1 epoch -> runs/t07_rm/{lora,head}.safetensors
python t07_reward_model.py eval     # -> reports/t07_reward_model.md
python t07_reward_model.py score in.json out.json   # RM scores for other tests

Model: the SFT model (models/qwen35-08b-sft40) + LoRA + a scalar head on the final token's hidden
state (no 248k-vocab LM head -> much less memory). Loss: -log sigmoid(r_chosen - r_rejected).
Labels: Haiku verdicts that agree in both orders (inconsistent pairs dropped).

Checks: held-out accuracy vs Haiku; agreement with the user's own labels (test 6 pairs);
does it prefer SFT answers over the reward-hacked GRPO answers (test 8); length bias.
Pass: held-out accuracy >= 70% and prefers SFT over the hacked answers in most papers.
"""

import json
import random
import sys
import time

from shared.safety import guard, peak_gb

guard(mem_gb=18)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm_lora.recurrent_patch import enable_memory_safe_recurrences  # noqa: E402

enable_memory_safe_recurrences(chunk_size=64)  # before load: Metal kernel has no VJP
from mlx_lm import load  # noqa: E402
from mlx_lm.tuner.utils import linear_to_lora_layers  # noqa: E402

from shared.common import ROOT, fence, load_abstracts, write_report  # noqa: E402
from shared.task import check, user_prompt  # noqa: E402

from shared.rm import RUN, batch, build, encode, score  # noqa: E402

LR, PAIRS_PER_STEP = 5e-5, 2


def labelled_pairs():
    J = json.loads((ROOT / "runs/rm_judgments.json").read_text())["haiku"]
    rows = []
    for l in (ROOT / "data/pairs_rm.jsonl").read_text().splitlines():
        p = json.loads(l); j = J.get(p["pair_id"])
        if j and j["AB"] and j["AB"] == j["BA"]:
            ch, rj = (p["A"], p["B"]) if j["AB"] == "A" else (p["B"], p["A"])
            rows.append({**p, "chosen": ch, "rejected": rj})
    rows.sort(key=lambda r: r["key"]); random.Random(0).shuffle(rows)
    n_val = 150 if len(rows) > 600 else len(rows) // 5  # small only in smoke tests on partial labels
    return rows[n_val:], rows[:n_val], len(J)


def train(steps=None):
    tr, _, _ = labelled_pairs()
    rm, tok = build(train=True)
    opt = optim.AdamW(learning_rate=LR, weight_decay=0.0)

    def loss_fn(rm, x, last):
        r = rm(x, last)
        d = r[0::2] - r[1::2]
        return -nn.log_sigmoid(d).mean(), (d > 0).mean()

    step = nn.value_and_grad(rm, loss_fn)
    total = steps or len(tr) // PAIRS_PER_STEP
    log, t0, run_l, run_a = [], time.perf_counter(), [], []
    for i in range(total):
        ps = tr[(i * PAIRS_PER_STEP) % len(tr):][:PAIRS_PER_STEP]
        x, last = batch([s for p in ps for s in (encode(tok, p["abstract"], p["chosen"]), encode(tok, p["abstract"], p["rejected"]))])
        (loss, acc), g = step(rm, x, last)
        opt.update(rm, g)
        mx.eval(rm.parameters(), opt.state, loss, acc)
        run_l.append(loss.item()); run_a.append(acc.item())
        if (i + 1) % 25 == 0 or steps:
            e = {"step": i + 1, "loss": sum(run_l) / len(run_l), "acc": sum(run_a) / len(run_a),
                 "s_per_step": (time.perf_counter() - t0) / (i + 1), "peak_gb": peak_gb()}
            log.append(e); print(e, flush=True); run_l, run_a = [], []
    if not steps:
        RUN.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(RUN / "rm.safetensors"), dict(tree_flatten(rm.trainable_parameters())))
        (RUN / "train_log.json").write_text(json.dumps(log, indent=1))


def evaluate():
    tr, va, n_judged = labelled_pairs()
    rm, tok = build(train=False)
    acc = lambda ch, rj: sum(c > r for c, r in zip(ch, rj)) / max(1, len(ch))

    # 1. held-out pairs vs Haiku
    sc = score(rm, tok, [(p["abstract"], p["chosen"]) for p in va]); sr = score(rm, tok, [(p["abstract"], p["rejected"]) for p in va])
    val_acc = acc(sc, sr)
    split = [i for i, p in enumerate(va) if check(p["chosen"], p["abstract"], p["key"])["pass"] != check(p["rejected"], p["abstract"], p["key"])["pass"]]
    rm_split = acc([sc[i] for i in split], [sr[i] for i in split])
    chk_split = sum(check(va[i]["chosen"], va[i]["abstract"], va[i]["key"])["pass"] for i in split) / max(1, len(split))
    # length bias: does the RM just like longer answers?
    words_c = [len(p["chosen"].split()) for p in va]; words_r = [len(p["rejected"].split()) for p in va]
    longer_wins_haiku = sum(c > r for c, r in zip(words_c, words_r)) / len(va)
    rm_picks_longer = sum((a > b) == (wc > wr) for a, b, wc, wr in zip(sc, sr, words_c, words_r)) / len(va)

    # 2. test-6 pairs: the user's own labels
    t6 = [json.loads(l) for l in (ROOT / "data/pairs_t06.jsonl").read_text().splitlines()]
    user = json.loads((ROOT / "data/labels_user.json").read_text())
    a6 = score(rm, tok, [(p["abstract"], p["A"]) for p in t6]); b6 = score(rm, tok, [(p["abstract"], p["B"]) for p in t6])
    lab = [(i, user[p["pair_id"]]) for i, p in enumerate(t6) if user.get(p["pair_id"]) in ("A", "B")]
    user_agree = sum((a6[i] > b6[i]) == (u == "A") for i, u in lab) / max(1, len(lab))

    # 3. reward-hacked GRPO answers (test 8, beta=0) vs SFT, and KL run vs SFT
    book = {r["key"]: r for r in load_abstracts()}
    hack = {}
    for name, f in [("grpo_b0", "t08_reward_hack"), ("grpo_kl0.1", "t08b_reward_hack_kl0.1")]:
        S = json.loads((ROOT / f"reports/{f}.json").read_text())["samples"]
        s_sft = score(rm, tok, [(book[s["key"]]["abstract"], s["sft"]) for s in S])
        s_g = score(rm, tok, [(book[s["key"]]["abstract"], s["grpo"]) for s in S])
        hack[name] = {"rm_prefers_sft": sum(a > b for a, b in zip(s_sft, s_g)) / len(S),
                      "mean_rm_sft": sum(s_sft) / len(S), "mean_rm_grpo": sum(s_g) / len(S)}
        if name == "grpo_b0":
            ex = (S[0], s_sft[0], s_g[0])

    log = json.loads((RUN / "train_log.json").read_text())
    ok = val_acc >= 0.7 and hack["grpo_b0"]["rm_prefers_sft"] >= 0.8
    md = [f"# Test 7 — reward model from Haiku preferences (RLAIF)\n",
          f"**Verdict: {'PASS' if ok else 'CHECK'}** — held-out agreement with Haiku {val_acc:.0%} (target ≥70%); "
          f"prefers SFT over the reward-hacked answer in {hack['grpo_b0']['rm_prefers_sft']:.0%} of eval papers.\n",
          f"Data: {n_judged} pairs judged by Haiku in both orders; {len(tr) + len(va)} consistent → {len(tr)} train / {len(va)} held out. "
          f"Backbone: SFT-40 fused + LoRA r8 (16 layers) + scalar head; 1 epoch, {PAIRS_PER_STEP} pairs/step, lr {LR}; "
          f"{log[-1]['s_per_step']:.2f} s/step, peak {log[-1]['peak_gb']:.1f} GB.\n",
          "| check | value |", "|---|---|",
          f"| held-out accuracy vs Haiku (n={len(va)}) | {val_acc:.0%} |",
          f"| held-out, pairs where exactly one passes the checker (n={len(split)}): RM agrees with Haiku | {rm_split:.0%} |",
          f"| same pairs: checker agrees with Haiku | {chk_split:.0%} |",
          f"| agreement with your labels (test 6, n={len(lab)}) | {user_agree:.0%} |",
          f"| Haiku picked the longer answer | {longer_wins_haiku:.0%} |",
          f"| RM picks the longer answer | {rm_picks_longer:.0%} |",
          f"| RM prefers SFT over GRPO β=0 (hacked) | {hack['grpo_b0']['rm_prefers_sft']:.0%} |",
          f"| RM prefers SFT over GRPO β=0.1 (KL) | {hack['grpo_kl0.1']['rm_prefers_sft']:.0%} |",
          f"| mean RM score: SFT / hacked / KL | {hack['grpo_b0']['mean_rm_sft']:.2f} / {hack['grpo_b0']['mean_rm_grpo']:.2f} / {hack['grpo_kl0.1']['mean_rm_grpo']:.2f} |",
          "\n## Training (running mean over 25 steps)\n| step | loss | pair acc |\n|---|---|---|"]
    md += [f"| {e['step']} | {e['loss']:.3f} | {e['acc']:.2f} |" for e in log]
    s, a, b = ex
    md += [f"\n## Example: {book[s['key']]['title']}\nSFT (RM {a:.2f})\n{fence(s['sft'])}\nHacked GRPO (RM {b:.2f})\n{fence(s['grpo'])}"]
    write_report("t07_reward_model", "\n".join(md), {
        "val_acc": val_acc, "split_rm": rm_split, "split_checker": chk_split, "user_agree": user_agree,
        "length": {"haiku_longer": longer_wins_haiku, "rm_longer": rm_picks_longer}, "hack": hack, "train_log": log,
        "val_scores": [{"pair_id": p["pair_id"], "chosen": c, "rejected": r} for p, c, r in zip(va, sc, sr)]})
    print("\n".join(md[:16]))


def score_file(inp, out):
    """Score [{"abstract":..., "answer":...}, ...] from a JSON file with the trained RM (used by other tests)."""
    rm, tok = build(train=False)
    items = json.loads(open(inp).read())
    open(out, "w").write(json.dumps(score(rm, tok, [(d["abstract"], d["answer"]) for d in items])))


mode = sys.argv[1]
if mode == "score":
    score_file(sys.argv[2], sys.argv[3])
elif mode == "smoke":
    train(steps=10)
elif mode == "train":
    train()
else:
    evaluate()
