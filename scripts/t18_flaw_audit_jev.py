"""Flaw audit with TypeSafe's Jev (System One model): typed yes/no judgments per answer.

Each model's greedy answer on the 60 eval papers is checked with one-judgment Noul questions;
the decision (flaw yes/no at p > 0.5) and the copy rate are computed in code.
Plain HTTP (POST https://api.typesafe.ai/v1/systemone), key in TYPESAFE_API_KEY.
Resumable cache: runs/t18_audit_jev.json. -> reports/t18_flaw_audit_jev.md / .json
python t18_flaw_audit_jev.py [probe]   # probe = 3 known cases only, prints raw answers
"""

import time
import json
import os
import re
import sys

import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from shared.common import ROOT, load_abstracts, write_report

URL, MODEL, YES = "https://api.typesafe.ai/v1/systemone", "jev-1.14.0", 0.5

# --- All question wording in one place. "flaw" = which answer counts as the flaw. ---
QUESTIONS = {
    "supported": ({"type": "noul",
                   "instructions": "Is every claim in `explanation` supported by `abstract`?",
                   "criteria": {"true": "Each statement matches what the abstract says, possibly simplified",
                                "false": "At least one statement contradicts the abstract, inverts a finding, "
                                         "gets a number wrong, or claims something the abstract does not say"}}, False),
    "method_correct": ({"type": "noul",
                        "instructions": "Does `key_method_line` name the main method or contribution that `abstract` introduces?",
                        "criteria": {"true": "Names the paper's own method, model, dataset or framework, by its name or a clear description",
                                     "false": "Is empty, or names a general topic, a baseline, or a different thing than the paper's contribution"}}, False),
    "newcomer_clear": ({"type": "noul",
                        "instructions": "Could a newcomer to machine learning understand `explanation` without looking up any terms?",
                        "criteria": {"true": "Technical terms are common or explained in plain words",
                                     "false": "Uses unexplained technical terms or acronyms a newcomer would not know"}}, False),
    "fluent": ({"type": "noul",
                "instructions": "Is every sentence in `explanation` grammatical and coherent?",
                "criteria": {"true": "Reads as normal, well-formed English",
                             "false": "Has a broken, incoherent, cut-off, or nonsensical sentence"}}, False),
    "repeats": ({"type": "noul",
                 "instructions": "Does `explanation` repeat the same phrase or idea in a way that adds nothing?",
                 "criteria": {"true": "A phrase, word pair, or point is repeated pointlessly, e.g. 'unstable and unstable'",
                              "false": "Each bullet adds new information"}}, True),
    "has_main_result": ({"type": "noul",
                         "instructions": "Does `explanation` say what the paper contributes or finds?",
                         "criteria": {"true": "States the paper's specific contribution or main result",
                                      "false": "Only gives background or generic statements, with no specific contribution or result"}}, False),
    "overall": ({"type": "score", "instructions": "How good is `explanation` as an explanation of `abstract` for a newcomer?",
                 "criteria": ["Useless: wrong, garbled, or empty", "Poor: major errors or missing the point",
                              "Okay: gets the gist with some errors or jargon", "Good: accurate and mostly clear",
                              "Excellent: accurate, clear, and names the key method"]}, None),
}
FLAWS = {"supported": "factual error", "method_correct": "wrong method", "newcomer_clear": "jargon",
         "fluent": "garbled", "repeats": "repetition", "has_main_result": "vague"}

book = {r["key"]: r for r in load_abstracts()}
eval_keys = json.loads((ROOT / "data/splits.json").read_text())["eval"]
R = lambda f: json.loads((ROOT / f"reports/{f}.json").read_text())
by_key = lambda samples, field: {s["key"]: s[field] for s in samples}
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
for _name, _rep, _field in (("Base (chat template)", "t28_base_answers", "greedy"),
                            ("Rejection sampling", "t25_rejection_sampling", "new")):
    if (ROOT / f"reports/{_rep}.json").exists():
        ANSWERS[_name] = by_key(R(_rep)["samples"], _field)
CACHE = ROOT / "runs/t18_audit_jev.json"


def state(abstract, answer):
    text = re.sub(r"<\|[^>]+\|>", "", answer).strip()
    method = [l for l in text.splitlines() if l.lower().lstrip("-• ").startswith("key method:")]
    return {"abstract": abstract, "explanation": text,
            "key_method_line": method[0].split(":", 1)[1].strip() if method else ""}


def copy_rate(t, a, n=5):
    w, A = re.findall(r"\w+", t.lower()), re.findall(r"\w+", a.lower())
    G = set(zip(*[A[i:] for i in range(n)]))
    g = list(zip(*[w[i:] for i in range(n)]))
    return sum(x in G for x in g) / max(1, len(g))


def ask(key, st):
    body = json.dumps({"model": MODEL, "state": st, "questions": {k: q for k, (q, _) in QUESTIONS.items()}}).encode()
    for attempt in range(5):
        req = urllib.request.Request(URL, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read())
            return {k: (v["noul"] if v["type"] == "noul" else v["score"]) for k, v in d["answers"].items()} | {"_usage": d.get("usage")}
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(2 * (attempt + 1)); continue
            raise RuntimeError(f"TypeSafe {e.code}: {e.read()[:300]!r}")  # a failed call is an error, never an answer
    raise RuntimeError("TypeSafe kept failing (429/5xx)")


def run(jobs):
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key:
        sys.exit("Set TYPESAFE_API_KEY (create one at https://console.typesafe.ai/)")
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(lambda mk: ask(key, state(book[mk[1]]["abstract"], ANSWERS[mk[0]][mk[1]])), jobs))


if sys.argv[1:] == ["probe"]:
    # known cases: SFT's DeepSeekMath loop (repetition), RLHF 'unstable and unstable', RLHF InstructGPT (good)
    jobs = [("SFT-40", "shao2024deepseekmath"), ("RLHF RM-gated β=0.1", "rafailov2024direct"),
            ("RLHF RM-gated β=0.1", "ouyang2022training")]
    jobs = [(m, k) for m, k in jobs if k in ANSWERS[m]] or [("SFT-40", eval_keys[0])]
    for (m, k), a in zip(jobs, (run(jobs))):
        print(m, k, "\n", ANSWERS[m][k], "\n", json.dumps(a, indent=1))
    sys.exit()

cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
todo = [(m, k) for m in ANSWERS for k in eval_keys if f"{m}|{k}" not in cache]
for i in range(0, len(todo), 60):  # save as we go
    for (m, k), a in zip(todo[i:i + 60], (run(todo[i:i + 60]))):
        cache[f"{m}|{k}"] = a
    CACHE.write_text(json.dumps(cache, indent=1))
    print(f"{min(i + 60, len(todo))}/{len(todo)}", flush=True)

rows = {}
for m in ANSWERS:
    tags = [cache[f"{m}|{k}"] for k in eval_keys]
    rows[m] = {name: sum((t[q] > YES) == QUESTIONS[q][1] for t in tags) / len(tags) for q, name in FLAWS.items()}
    rows[m]["overall (0-4)"] = sum(t["overall"] for t in tags) / len(tags)
    rows[m]["5-gram copy rate"] = sum(copy_rate(ANSWERS[m][k], book[k]["abstract"]) for k in eval_keys) / len(eval_keys)
tokens = sum((t.get("_usage") or {}).get("input_tokens", 0) for t in cache.values() if isinstance(t, dict))
cols = list(FLAWS.values()) + ["overall (0-4)", "5-gram copy rate"]
md = [f"# Flaw audit with Jev ({MODEL}; flaw = p > {YES}; greedy answers, 60 eval papers)\n",
      "| model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
md += [f"| {m} | " + " | ".join(f"{r[c]:.2f}" if c.startswith("overall") else f"{r[c]:.0%}" for c in cols) + " |" for m, r in rows.items()]
md.append(f"\nInput tokens billed: {tokens:,}")
write_report("t18_flaw_audit_jev", "\n".join(md), {"rows": rows, "questions": {k: q for k, (q, _) in QUESTIONS.items()}, "tags": cache})
print("\n".join(md))
