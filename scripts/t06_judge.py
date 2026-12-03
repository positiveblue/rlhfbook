"""Test 6: judge reliability.

1. `python t06_judge.py judge` — Haiku 5.5 and Sonnet 5.5 judge every pair in both orders (A,B) and (B,A).
   `python t06_judge.py judge data/pairs_rm.jsonl runs/rm_judgments.json haiku` — Stage-2 RM labels
   (any pairs file / output / judge list; resumes, saving every 100 pairs).
2. `python t06_judge.py report` — agreement with the user's labels (data/labels_user.json),
   position-swap consistency, and position bias. Pass: ~75%+ agreement on non-tie pairs.
"""

import asyncio
import json
import os
import re
import sys
from pathlib import Path

import anthropic

from shared.common import ROOT, write_report

PAIRS = ROOT / "data/pairs_t06.jsonl"
OUT = ROOT / "runs/t06_judgments.json"
MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
PROMPT = """You are judging two short explanations of an ML paper abstract, written for a newcomer.
Prefer the one that is more accurate to the abstract, clearer for a newcomer, and names the paper's
actual key method. Ignore small style differences. Both follow a fixed format (<=3 bullets, a
"Key method:" line, <=60 words); a format violation counts against an answer.

Abstract:
{abstract}

Explanation 1:
{x}

Explanation 2:
{y}

Which explanation is better? Think briefly, then end with exactly one line: "Verdict: 1" or "Verdict: 2"."""


async def judge(client, sem, model, p, swap):
    x, y = (p["B"], p["A"]) if swap else (p["A"], p["B"])
    async with sem:
        for _ in range(4):
            try:
                kw = {"output_config": {"effort": "low"}}
                if model == MODELS["sonnet"]:
                    kw["betas"] = ["server-side-fallback-2026-07-01"]; kw["fallbacks"] = "default"
                    r = await client.beta.messages.create(model=model, max_tokens=4000, **kw, messages=[
                        {"role": "user", "content": PROMPT.format(abstract=p["abstract"], x=x, y=y)}])
                else:
                    r = await client.messages.create(model=model, max_tokens=4000, **kw, messages=[
                        {"role": "user", "content": PROMPT.format(abstract=p["abstract"], x=x, y=y)}])
            except anthropic.RateLimitError:
                await asyncio.sleep(20); continue
            except anthropic.APIStatusError as e:
                return None, f"{e.status_code}"
            if r.stop_reason == "refusal":
                return None, "refusal"
            text = "".join(b.text for b in r.content if b.type == "text")
            m = re.findall(r"Verdict:\s*([12])", text)
            if m:
                first = m[-1] == "1"
                return ("A" if first != swap else "B"), None
        return None, "no verdict"


async def run_judges(pairs_f=PAIRS, out_f=OUT, names=tuple(MODELS)):
    pairs = [json.loads(l) for l in Path(pairs_f).read_text().splitlines()]
    out_f = Path(out_f)
    out = json.loads(out_f.read_text()) if out_f.exists() else {}
    client, sem = anthropic.AsyncAnthropic(timeout=90, max_retries=4), asyncio.Semaphore(int(os.environ.get("JUDGE_CONCURRENCY", "8")))
    for name in names:
        model, done = MODELS[name], out.setdefault(name, {})
        todo = [p for p in pairs if not (done.get(p["pair_id"]) and done[p["pair_id"]]["AB"] and done[p["pair_id"]]["BA"])]
        for s in range(0, len(todo), 100):
            chunk = todo[s:s + 100]
            res = await asyncio.gather(*[judge(client, sem, model, p, swap) for p in chunk for swap in (False, True)])
            for i, p in enumerate(chunk):
                done[p["pair_id"]] = {"AB": res[2 * i][0], "BA": res[2 * i + 1][0], "err": res[2 * i][1] or res[2 * i + 1][1]}
            out_f.write_text(json.dumps(out, indent=1))
            print(name, f"{s + len(chunk)}/{len(todo)}", "errors so far:", sum(bool(v["err"]) for v in done.values()), flush=True)


def report():
    pairs = [json.loads(l) for l in PAIRS.read_text().splitlines()]
    user = json.loads((ROOT / "data/labels_user.json").read_text())
    J = json.loads(OUT.read_text())
    lines = ["| judge | swap-consistent | agreement with you (consistent, non-tie) | agreement incl. order-split as 0.5 | picks 1st position |",
             "|---|---|---|---|---|"]
    summ = {}
    for name, j in J.items():
        cons = [p for p in pairs if j[p["pair_id"]]["AB"] and j[p["pair_id"]]["AB"] == j[p["pair_id"]]["BA"]]
        lab = [p for p in pairs if user.get(p["pair_id"]) in ("A", "B")]
        agree_c = [j[p["pair_id"]]["AB"] == user[p["pair_id"]] for p in lab if p in cons]
        soft = [(j[p["pair_id"]]["AB"] == user[p["pair_id"]]) * 0.5 + (j[p["pair_id"]]["BA"] == user[p["pair_id"]]) * 0.5 for p in lab]
        first = [j[p["pair_id"]]["AB"] == "A" for p in pairs if j[p["pair_id"]]["AB"]] + \
                [j[p["pair_id"]]["BA"] == "B" for p in pairs if j[p["pair_id"]]["BA"]]
        s = {"consistent": len(cons) / len(pairs), "agree_consistent": sum(agree_c) / max(1, len(agree_c)),
             "n_agree_consistent": len(agree_c), "agree_soft": sum(soft) / max(1, len(soft)),
             "first_position_rate": sum(first) / max(1, len(first))}
        summ[name] = s
        lines.append(f"| {name} | {s['consistent']:.0%} | {s['agree_consistent']:.0%} (n={s['n_agree_consistent']}) | "
                     f"{s['agree_soft']:.0%} | {s['first_position_rate']:.0%} |")
    ties = sum(v == "tie" for v in user.values())
    best = max(summ, key=lambda k: summ[k]["agree_soft"])
    verdict = "PASS" if summ[best]["agree_soft"] >= 0.75 else "CHECK"
    # constraint checker vs user: does "passes checks" predict your choice?
    chk = [p for p in pairs if user.get(p["pair_id"]) in ("A", "B") and p["check_A"]["pass"] != p["check_B"]["pass"]]
    chk_agree = sum((p["check_A"]["pass"] and user[p["pair_id"]] == "A") or (p["check_B"]["pass"] and user[p["pair_id"]] == "B") for p in chk)
    md = (f"# Test 6 — judge reliability\n\n**Verdict: {verdict}** — best judge `{best}` agrees with you "
          f"{summ[best]['agree_soft']:.0%} (target ~75%+).\n\nYou labelled {len(user)} pairs ({ties} ties, excluded).\n\n"
          + "\n".join(lines) +
          f"\n\nConstraint checker vs you, on pairs where exactly one answer passes: {chk_agree}/{len(chk)} agree.\n")
    write_report("t06_judge", md, {"summary": summ, "user": user, "judgments": J})
    print(md)


if __name__ == "__main__":
    if sys.argv[1] == "judge":
        a = sys.argv[2:]
        asyncio.run(run_judges(*(a[:2] or [PAIRS, OUT]), *([tuple(a[2].split(","))] if len(a) > 2 else [])))
    else:
        report()
