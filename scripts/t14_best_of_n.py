"""Section 2 bridge: best-of-N with the reward model (rejection sampling at inference).

SFT-40 samples 16 answers per eval paper (temp 1.0); the RM scores all; best-of-N = highest RM
score among the first N, N in {1, 2, 4, 8, 16}. For each N: checker pass, words, RM score, and
Haiku win rate vs the SFT greedy answer. -> reports/t14_best_of_n.md / .json
"""

import asyncio
import json

from shared.common import ROOT, fence, write_report
from shared.evalkit import rm_scores
from shared.task import check

K, NS = 16, (1, 2, 4, 8, 16)


def sample():
    from shared.safety import guard
    guard()
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler
    from shared.common import BASE_MODEL, load_abstracts
    from shared.task import user_prompt
    splits = json.loads((ROOT / "data/splits.json").read_text())
    book = {r["key"]: r for r in load_abstracts()}
    ev = [book[k] for k in splits["eval"]]
    model, tok = load(BASE_MODEL, adapter_path=str(ROOT / "runs/t05_sft_40"))
    ids = lambda r: (lambda x: x["input_ids"] if isinstance(x, dict) else list(x))(tok.apply_chat_template(
        [{"role": "user", "content": user_prompt(r["abstract"])}], tokenize=True, add_generation_prompt=True, enable_thinking=False))
    outs = []
    for s in range(0, len(ev), 4):  # 4 papers x 16 samples
        outs += batch_generate(model, tok, [ids(r) for r in ev[s:s + 4] for _ in range(K)], max_tokens=160,
                               sampler=make_sampler(temp=1.0)).texts
    return ev, [outs[i * K:(i + 1) * K] for i in range(len(ev))]


ev, groups = sample()
flat = rm_scores([(r["abstract"], o) for r, g in zip(ev, groups) for o in g])
scores = [flat[i * K:(i + 1) * K] for i in range(len(ev))]
sft = {s["key"]: s for s in json.loads((ROOT / "reports/t05_sft_room_40.json").read_text())["samples"]}

import anthropic  # noqa: E402
from t06_judge import MODELS, judge  # noqa: E402

picks = {n: [g[max(range(n), key=lambda j: sc[j])] for g, sc in zip(groups, scores)] for n in NS}
pick_rm = {n: [max(sc[:n]) for sc in scores] for n in NS}


async def run():
    client, sem = anthropic.AsyncAnthropic(), asyncio.Semaphore(16)
    jobs = [(n, i, sw) for n in NS for i in range(len(ev)) for sw in (False, True)]
    res = await asyncio.gather(*[judge(client, sem, MODELS["haiku"], {"abstract": ev[i]["abstract"], "A": picks[n][i],
                                                                      "B": sft[ev[i]["key"]]["greedy"]}, sw) for n, i, sw in jobs])
    win = {n: 0.0 for n in NS}
    for (n, i, sw), (v, _) in zip(jobs, res):
        win[n] += (v == "A") * 0.5 / len(ev)
    return win


win = asyncio.run(run())
rows = []
for n in NS:
    cs = [check(o, r["abstract"], r["key"]) for o, r in zip(picks[n], ev)]
    rows.append({"n": n, "pass": sum(c["pass"] for c in cs) / len(cs), "words": sum(c["words"] for c in cs) / len(cs),
                 "rm": sum(pick_rm[n]) / len(ev), "judge_win_vs_sft_greedy": win[n]})
md = ["# Best-of-N with the reward model (SFT-40 samples, 60 eval papers)\n",
      "| N | checker pass | words | mean RM score of pick | Haiku prefers pick over SFT greedy |", "|---|---|---|---|---|"]
md += [f"| {r['n']} | {r['pass']:.0%} | {r['words']:.1f} | {r['rm']:.2f} | {r['judge_win_vs_sft_greedy']:.0%} |" for r in rows]
md += [f"\n## {ev[0]['title']}: worst vs best of 16 by RM",
       f"worst (RM {min(scores[0]):.2f})\n{fence(groups[0][min(range(K), key=lambda j: scores[0][j])])}",
       f"best (RM {max(scores[0]):.2f})\n{fence(picks[16][0])}"]
write_report("t14_best_of_n", "\n".join(md), {"rows": rows, "samples": [
    {"key": r["key"], "samples": g, "rm": sc} for r, g, sc in zip(ev, groups, scores)]})
print("\n".join(md[:8]))
