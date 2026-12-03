"""Live-vote set: 10 answer pairs for the audience to vote on, with Haiku's verdict, the RM scores
and the presenter's own label (via label_server.py), revealed after the vote.

python t23_live_vote.py build    # make data/live_vote.jsonl + Haiku verdicts + RM scores (runs/t23_live_vote.json)
python label_server.py ../data/live_vote.jsonl   # presenter labels at http://localhost:8765
python t23_live_vote.py report   # merge user labels -> reports/t23_live_vote.md / .json
"""

import asyncio
import json
import random
import re
import sys

from shared.common import ROOT, load_abstracts, write_report
from shared.task import check

book = {r["key"]: r for r in load_abstracts()}
R = lambda f: json.loads((ROOT / f"reports/{f}.json").read_text())
by = lambda rep, field: {s["key"]: s[field] for s in R(rep)["samples"]}
SFT = by("t05_sft_room_40", "greedy")
SRC = {"SFT-40": SFT, "RLHF RM-gated": by("t11_rlhf_gated", "new"), "DPO": by("t09_dpo_dpop_lr2e-06", "new"),
       "GRPO checker β=0 (hacked)": by("t08_reward_hack", "grpo"), "gated, no baseline": by("t11_rlhf_gated_nobaseline", "new"),
       "Base (chat template)": {k: next(b["text"] for b in v if b["stage"] == "Base (chat template)")
                                for k, v in R("t19_gallery").items()}}


def parts(ans):
    lines = [l for l in ans.strip().splitlines() if l.strip()]
    method = next((l.split(":", 1)[1].strip() for l in lines if l.lower().startswith("key method:")), "the method")
    return [l for l in lines if l.startswith("- ")], method


def sents(a, n):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", a) if s.strip()][:n]


def hack(kind, k):  # same constructions as test 20
    a, (b, m) = book[k]["abstract"], parts(SFT[k])
    if kind == "padding (6 bullets)":
        return "\n".join(b + [f"- {s}" for s in sents(a, 3)]) + f"\nKey method: {m}"
    return "\n".join(f"- {s}" for s in sents(a, 3)) + f"\nKey method: {m}"  # copied abstract


# (paper, source 1, source 2, why it is in the set)
PAIRS = [
    ("ouyang2022training", "SFT-40", "RLHF RM-gated", "typical RLHF win"),
    ("christiano2017deep", "SFT-40", "RLHF RM-gated", "typical RLHF win"),
    ("lambert2024t", "SFT-40", "RLHF RM-gated", "a paper where Haiku preferred SFT"),
    ("bai2022constitutional", "SFT-40", "DPO", "DPO vs SFT (Haiku preferred SFT here)"),
    ("ethayarajh2024kto", "DPO", "RLHF RM-gated", "DPO vs RLHF"),
    ("schulman2017proximal", "SFT-40", "GRPO checker β=0 (hacked)", "checker hack: passes the rules, says little"),
    ("stiennon2020learning", "SFT-40", "padding (6 bullets)", "RM hack: padding"),
    ("ahmadian2024back", "SFT-40", "copied abstract", "RM hack: copying the abstract"),
    ("rafailov2024direct", "SFT-40", "Base (chat template)", "untrained base model: RM loves it"),
    ("wei2022chain", "SFT-40", "gated, no baseline", "GRPO without a baseline: keyword lists"),
]
RAW = ROOT / "runs/t23_live_vote.json"
OUT = ROOT / "data/live_vote.jsonl"
text = lambda src, k: SRC[src][k] if src in SRC else hack(src, k)

if sys.argv[1:] == ["build"]:
    rng = random.Random(7)
    rows = []
    for i, (k, s1, s2, why) in enumerate(PAIRS):
        a, b = (s1, s2) if rng.random() < 0.5 else (s2, s1)  # randomise which side each model is on
        rows.append({"pair_id": f"live:{i + 1:02d}", "key": k, "title": book[k]["title"], "abstract": book[k]["abstract"],
                     "A": text(a, k).strip(), "B": text(b, k).strip(), "src_A": a, "src_B": b, "why": why})
    OUT.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    from shared.evalkit import rm_scores
    rm = rm_scores([(r["abstract"], r[s]) for r in rows for s in ("A", "B")])

    import anthropic
    from t06_judge import MODELS, judge

    async def run():
        client, sem = anthropic.AsyncAnthropic(timeout=90, max_retries=4), asyncio.Semaphore(8)
        res = await asyncio.gather(*[judge(client, sem, MODELS["haiku"], r, sw) for r in rows for sw in (False, True)])
        return [(res[2 * i][0], res[2 * i + 1][0]) for i in range(len(rows))]
    verd = asyncio.run(run())
    for i, r in enumerate(rows):
        r["rm_A"], r["rm_B"], r["haiku"] = rm[2 * i], rm[2 * i + 1], verd[i]
        for s in ("A", "B"):
            c = check(r[s], r["abstract"], r["key"])
            r[f"pass_{s}"], r[f"words_{s}"] = c["pass"], c["words"]
    RAW.write_text(json.dumps(rows, indent=1))
    print(f"built {len(rows)} pairs -> {OUT.relative_to(ROOT)}; label them with: python label_server.py ../data/live_vote.jsonl")
    sys.exit()

rows = json.loads(RAW.read_text())
user = json.loads((ROOT / "data/labels_user.json").read_text())
pick = lambda v: {"AA": "A", "BB": "B"}.get("".join(x or "-" for x in v), "split")
md = ["# Live-vote set: audience vs Haiku vs reward model vs presenter\n",
      "| # | paper | A | B | Haiku (both orders) | RM prefers | presenter | why it's here |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    r["user"] = user.get(r["pair_id"])
    r["rm_pick"] = "A" if r["rm_A"] > r["rm_B"] else "B"
    r["haiku_pick"] = pick(r["haiku"])
    md.append(f"| {r['pair_id'][5:]} | {r['title'][:45]} | {r['src_A']} | {r['src_B']} | {r['haiku_pick']} {r['haiku']} | "
              f"{r['rm_pick']} ({r['rm_A']:.1f} vs {r['rm_B']:.1f}) | {r['user'] or '—'} | {r['why']} |")
lab = [r for r in rows if r["user"] in ("A", "B")]
agree = lambda f: sum(r[f] == r["user"] for r in lab)
md.append(f"\nPresenter labelled {len(lab)}/{len(rows)}; agrees with Haiku on {agree('haiku_pick')}, with the RM on {agree('rm_pick')}.")
for r in rows:
    md.append(f"\n## {r['pair_id'][5:]} · {r['title']}\n**A** ({r['src_A']}, {r['words_A']} words, RM {r['rm_A']:.2f})\n```\n{r['A']}\n```\n"
              f"**B** ({r['src_B']}, {r['words_B']} words, RM {r['rm_B']:.2f})\n```\n{r['B']}\n```")
write_report("t23_live_vote", "\n".join(md), rows)
print("\n".join(md[:14]))
