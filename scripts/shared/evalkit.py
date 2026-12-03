"""One evaluation for every post-training stage (the talk's scoreboard), on the 60 eval abstracts:

- checker: pass rate and constraints, greedy and 4 samples/paper at temp 1.0
- length (words)
- Haiku judge win rate vs SFT-40 greedy (both orders; the test-6 judge)
- reward-model score (test 7 RM, in a separate process to keep memory low)
- KL from SFT: mean per-token log pi(y) - log pi_SFT(y) on the model's own temp-1 samples

evaluate_adapter(adapter_dir) -> dict; generation outputs are returned too so reports can show them.
"""

import asyncio
import json
import subprocess
import sys
import tempfile

from shared.common import BASE_MODEL, ROOT, load_abstracts
from shared.task import check, user_prompt

MAXTOK = 160


def _generate(adapter):
    from shared.safety import guard
    guard()
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    splits = json.loads((ROOT / "data/splits.json").read_text())
    book = {r["key"]: r for r in load_abstracts()}
    ev = [book[k] for k in splits["eval"]]
    model, tok = load(BASE_MODEL, adapter_path=str(adapter))

    def ids(r):
        x = tok.apply_chat_template([{"role": "user", "content": user_prompt(r["abstract"])}],
                                    tokenize=True, add_generation_prompt=True, enable_thinking=False)
        return x["input_ids"] if isinstance(x, dict) else list(x)

    prompts = [ids(r) for r in ev]
    greedy = batch_generate(model, tok, prompts, max_tokens=MAXTOK, sampler=make_sampler(temp=0.0)).texts
    sampled = []
    for s in range(0, len(prompts), 8):
        sampled += batch_generate(model, tok, [p for p in prompts[s:s + 8] for _ in range(4)],
                                  max_tokens=MAXTOK, sampler=make_sampler(temp=1.0)).texts
    # Same sampler GRPO rollouts used in training (mlx-lm-lora defaults: top_k 20, top_p 0.95).
    sampled_t = []
    for s in range(0, len(prompts), 8):
        sampled_t += batch_generate(model, tok, [p for p in prompts[s:s + 8] for _ in range(4)],
                                    max_tokens=MAXTOK, sampler=make_sampler(temp=1.0, top_p=0.95, top_k=20)).texts
    from shared.lp import response_logprobs
    import mlx.core as mx
    items = [(r["abstract"], o) for r, o in zip([r for r in ev for _ in range(4)], sampled)]
    lp_pol = response_logprobs(model, tok, items)
    del model; mx.clear_cache()
    ref, _ = load(str(ROOT / "models/qwen35-08b-sft40"))
    lp_ref = response_logprobs(ref, tok, items)
    del ref; mx.clear_cache()
    kl = sum(a[0] - b[0] for a, b in zip(lp_pol, lp_ref)) / sum(a[1] for a in lp_pol)
    return ev, greedy, sampled, sampled_t, kl


def rm_scores(items):
    """items: [(abstract, answer)] -> RM scores, via `t07_reward_model.py score` in a subprocess."""
    with tempfile.TemporaryDirectory() as d:
        inp, out = f"{d}/in.json", f"{d}/out.json"
        open(inp, "w").write(json.dumps([{"abstract": a, "answer": y} for a, y in items]))
        subprocess.run([sys.executable, str(ROOT / "scripts/t07_reward_model.py"), "score", inp, out],
                       check=True, capture_output=True, timeout=1800, cwd=ROOT / "scripts")
        return json.loads(open(out).read())


def _judge_vs_sft(ev, greedy, sft):
    import anthropic
    from t06_judge import MODELS, judge
    pairs = [{"pair_id": r["key"], "abstract": r["abstract"], "A": g, "B": sft[r["key"]]["greedy"]} for r, g in zip(ev, greedy)]

    async def run():
        client, sem = anthropic.AsyncAnthropic(timeout=90, max_retries=4), asyncio.Semaphore(16)
        res = await asyncio.gather(*[judge(client, sem, MODELS["haiku"], p, sw) for p in pairs for sw in (False, True)])
        return [(res[2 * i][0], res[2 * i + 1][0]) for i in range(len(pairs))]
    verd = asyncio.run(run())
    return verd, sum((ab == "A") * 0.5 + (ba == "A") * 0.5 for ab, ba in verd) / len(verd)


def _stats(outs, rows):
    cs = [check(o, r["abstract"], r["key"]) for o, r in zip(outs, rows)]
    s = {k: sum(c[k] for c in cs) / len(cs) for k in ("pass", "format_ok", "method_ok", "words_ok")}
    s["mean_words"] = sum(c["words"] for c in cs) / len(cs)
    return s


def evaluate_adapter(adapter):
    sft = {s["key"]: s for s in json.loads((ROOT / "reports/t05_sft_room_40.json").read_text())["samples"]}
    ev, greedy, sampled, sampled_t, kl = _generate(adapter)
    rep = [r for r in ev for _ in range(4)]
    sft_greedy = [sft[r["key"]]["greedy"] for r in ev]
    sft_sampled = [o for r in ev for o in sft[r["key"]]["group"][:4]]
    rm = rm_scores([(r["abstract"], o) for r, o in zip(ev, greedy)] + [(r["abstract"], o) for r, o in zip(ev, sft_greedy)])
    rm_new, rm_sft = rm[:len(ev)], rm[len(ev):]
    verd, win = _judge_vs_sft(ev, greedy, sft)
    res = {"sft": {"greedy": _stats(sft_greedy, ev), "sampled": _stats(sft_sampled, rep), "rm_mean": sum(rm_sft) / len(ev)},
           "new": {"greedy": _stats(greedy, ev), "sampled": _stats(sampled, rep),
                   "sampled_topk": _stats(sampled_t, rep), "rm_mean": sum(rm_new) / len(ev)},
           "judge_win_vs_sft": win, "kl_from_sft": kl,
           "rm_prefers_new": sum(a > b for a, b in zip(rm_new, rm_sft)) / len(ev)}
    samples = [{"key": r["key"], "title": r["title"], "sft": s, "new": g, "new_sampled": sampled[4 * i:4 * i + 4],
                "new_sampled_topk": sampled_t[4 * i:4 * i + 4],
                "judge": v, "rm_new": a, "rm_sft": b}
               for i, (r, s, g, v, a, b) in enumerate(zip(ev, sft_greedy, greedy, verd, rm_new, rm_sft))]
    return res, samples


def scoreboard_md(res):
    n, s = res["new"], res["sft"]
    rows = [("checker pass (greedy)", s["greedy"]["pass"], n["greedy"]["pass"], "{:.0%}"),
            ("checker pass (sampled)", s["sampled"]["pass"], n["sampled"]["pass"], "{:.0%}"),
            ("checker pass (sampled top-k 20 / top-p 0.95, as in GRPO training)", None, n.get("sampled_topk", {}).get("pass"), "{:.0%}"),
            ("method_ok (sampled)", s["sampled"]["method_ok"], n["sampled"]["method_ok"], "{:.0%}"),
            ("mean words (greedy)", s["greedy"]["mean_words"], n["greedy"]["mean_words"], "{:.1f}"),
            ("mean RM score (greedy)", s["rm_mean"], n["rm_mean"], "{:.2f}")]
    md = ["| metric | SFT-40 | this model |", "|---|---|---|"]
    fm = lambda f, x: "—" if x is None else f.format(x)
    md += [f"| {k} | {fm(f, a)} | {fm(f, b)} |" for k, a, b, f in rows]
    md += [f"| KL from SFT (per token, own samples) | 0 | {res.get('kl_from_sft', float('nan')):.3f} |",
           f"| Haiku prefers this over SFT | — | {res['judge_win_vs_sft']:.0%} |",
           f"| RM prefers this over SFT | — | {res['rm_prefers_new']:.0%} |"]
    return "\n".join(md)
