"""Flaw audit: Haiku tags each model's greedy answer on the 60 eval papers with flaw types.

Flaws (booleans): factual_error, wrong_method, copies_jargon, garbled, vague; plus overall 1-5.
Plus a mechanical copy rate (share of the answer's 5-grams found verbatim in the abstract).
Resumable cache: runs/t18_audit.json. -> reports/t18_flaw_audit.md / .json
"""

import asyncio
import json
import re

import anthropic

from shared.common import ROOT, load_abstracts, write_report
from t06_judge import MODELS

FLAWS = ["factual_error", "wrong_method", "copies_jargon", "garbled", "vague"]
PROMPT = """You are auditing a short explanation of an ML paper abstract. The explanation was meant for a
newcomer: <=3 bullets, then a "Key method:" line naming the paper's main method, <=60 words.

<abstract>
{abstract}
</abstract>

<explanation>
{answer}
</explanation>

Tag each flaw true or false:
- factual_error: states something the abstract contradicts or does not support (wrong numbers, wrong claims, inverted findings).
- wrong_method: the "Key method:" line is missing, or names something other than the paper's actual main method/contribution.
- copies_jargon: mostly reuses the abstract's wording or leaves technical terms unexplained, so a newcomer would not understand it.
- garbled: ungrammatical, incoherent, repeated words or phrases, or cut off.
- vague: misses the paper's main contribution or result, or is too generic to be useful.
Then overall: 1 (useless) to 5 (excellent explanation for a newcomer).

Reply with only a JSON object: {{"factual_error": bool, "wrong_method": bool, "copies_jargon": bool, "garbled": bool, "vague": bool, "overall": int, "note": "<=15 words"}}"""

CACHE = ROOT / "runs/t18_audit.json"
book = {r["key"]: r for r in load_abstracts()}
eval_keys = json.loads((ROOT / "data/splits.json").read_text())["eval"]
R = lambda f: json.loads((ROOT / f"reports/{f}.json").read_text())


def by_key(samples, field):
    return {s["key"]: s[field] for s in samples}


bon = R("t14_best_of_n")["samples"]
ANSWERS = {
    "SFT-40": by_key(R("t05_sft_room_40")["samples"], "greedy"),
    "Best-of-16 (RM)": {s["key"]: s["samples"][max(range(16), key=lambda j: s["rm"][j])] for s in bon},
    "DPO (DPOP)": by_key(R("t09_dpo_dpop_lr2e-06")["samples"], "new"),
    "GRPO checker β=0 (hacked)": by_key(R("t08_reward_hack")["samples"], "grpo"),
    "GRPO checker β=0.1": by_key(R("t08b_reward_hack_kl0.1")["samples"], "grpo"),
    "RLHF RM β=0.3": by_key(R("t11_rlhf_rm_b0.3")["samples"], "new"),
    "RLHF RM-gated β=0.1": by_key(R("t11_rlhf_gated")["samples"], "new"),
}


def copy_rate(t, a, n=5):
    w, A = re.findall(r"\w+", t.lower()), re.findall(r"\w+", a.lower())
    G = set(zip(*[A[i:] for i in range(n)]))
    g = list(zip(*[w[i:] for i in range(n)]))
    return sum(x in G for x in g) / max(1, len(g))


async def audit(client, sem, abstract, answer):
    async with sem:
        for _ in range(4):
            try:
                m = await client.messages.create(model=MODELS["haiku"], max_tokens=4000, output_config={"effort": "low"}, messages=[
                    {"role": "user", "content": PROMPT.format(abstract=abstract, answer=answer)}])
                t = "".join(b.text for b in m.content if b.type == "text")
                return json.loads(t[t.index("{"):t.rindex("}") + 1])
            except anthropic.RateLimitError:
                await asyncio.sleep(20)
            except (ValueError, json.JSONDecodeError, anthropic.APIError):
                await asyncio.sleep(2)
        return None


async def main():
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    client, sem = anthropic.AsyncAnthropic(), asyncio.Semaphore(16)
    jobs = [(m, k) for m in ANSWERS for k in eval_keys if f"{m}|{k}" not in cache]
    res = await asyncio.gather(*[audit(client, sem, book[k]["abstract"], ANSWERS[m][k]) for m, k in jobs])
    for (m, k), r in zip(jobs, res):
        if r:
            cache[f"{m}|{k}"] = r
    CACHE.write_text(json.dumps(cache, indent=1))
    return cache


cache = asyncio.run(main())
rows = {}
for m in ANSWERS:
    tags = [cache[f"{m}|{k}"] for k in eval_keys if f"{m}|{k}" in cache]
    rows[m] = {f: sum(bool(t.get(f)) for t in tags) / len(tags) for f in FLAWS}
    rows[m]["overall"] = sum(t.get("overall", 0) for t in tags) / len(tags)
    rows[m]["copy_rate"] = sum(copy_rate(ANSWERS[m][k], book[k]["abstract"]) for k in eval_keys) / len(eval_keys)
    rows[m]["n"] = len(tags)
md = ["# Flaw audit (Haiku tags, greedy answers, 60 eval papers)\n",
      "| model | factual error | wrong method | copies / jargon | garbled | vague | overall (1-5) | 5-gram copy rate |",
      "|---|---|---|---|---|---|---|---|"]
md += [f"| {m} | " + " | ".join(f"{r[f]:.0%}" for f in FLAWS) + f" | {r['overall']:.2f} | {r['copy_rate']:.0%} |" for m, r in rows.items()]
write_report("t18_flaw_audit", "\n".join(md), {"rows": rows, "tags": cache, "answers": ANSWERS})
print("\n".join(md))
