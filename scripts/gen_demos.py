"""Stage 1: generate SFT demos with Claude Haiku 5.5 for the abstract-explanation task.

- Fixed split (data/splits.json): ~60 held-out eval abstracts incl. showcase classics
  (InstructGPT, DPO, GRPO, ...) are NEVER used for training.
- Each demo is checked by the same constraint checker used as the RL reward;
  failures are retried once with the checker's feedback, then dropped.
Usage: python gen_demos.py --n 150
"""

import argparse
from pathlib import Path
import asyncio
import json
import random

import anthropic

from shared.common import ROOT, load_abstracts
from shared.task import check, gold_methods, user_prompt

MODEL = "claude-haiku-5-5"
SHOWCASE = ["ouyang2022training", "rafailov2024direct", "shao2024deepseekmath", "schulman2017proximal",
            "christiano2017deep", "stiennon2020learning", "bai2022constitutional", "ahmadian2024back"]
SYSTEM = ("You write very short explanations of ML papers for newcomers (smart, but new to the field). "
          "Plain words, no hype. Hard budget: 3 bullets of at most 15 words each, plus the method line; "
          "the whole answer must be under 55 words. Cut details (numbers, datasets) before cutting clarity. "
          "Output only the explanation.\n\nExample of the right length and shape:\n"
          "- Language models learn to give answers people prefer, not just likely text.\n"
          "- People compare pairs of answers; a reward model learns to predict their choice.\n"
          "- Reinforcement learning then tunes the model to score highly on that reward.\n"
          "Key method: RLHF")


def make_splits(rows, n_eval=60):
    f = ROOT / "data/splits.json"
    if f.exists():
        return json.loads(f.read_text())
    keys = [r["key"] for r in rows]
    show = [k for k in SHOWCASE if k in keys]
    rest = [k for k in keys if k not in show]
    random.Random(0).shuffle(rest)
    splits = {"showcase": show, "eval": show + rest[:n_eval - len(show)], "train": rest[n_eval - len(show):]}
    f.write_text(json.dumps(splits, indent=1))
    return splits


async def one(client, sem, row):
    # Teacher-only hint: the labelled key method (data/methods.json). The stored SFT example uses the
    # plain prompt, so the student must find the method itself; demos then agree with the verifier.
    gold = gold_methods(row["key"])
    hint = f"\n\n(Private hint, do not mention it: the key method is \"{gold[0]}\"; other accepted names: {gold[1:]}.)" if gold else ""
    msgs = [{"role": "user", "content": user_prompt(row["abstract"]) + hint}]
    async with sem:
        for attempt in range(4):
            try:
                r = await client.messages.create(model=MODEL, max_tokens=2000, system=SYSTEM, messages=msgs,
                                                 output_config={"effort": "low"})
            except anthropic.RateLimitError:
                await asyncio.sleep(20); continue
            except anthropic.APIStatusError as e:
                return {"key": row["key"], "error": f"{e.status_code}: {e.message}"}
            if r.stop_reason == "refusal":
                return {"key": row["key"], "error": "refusal"}
            text = "".join(b.text for b in r.content if b.type == "text").strip()
            c = check(text, row["abstract"], row["key"])
            usage = {"in": r.usage.input_tokens, "out": r.usage.output_tokens}
            if c["pass"]:
                return {"key": row["key"], "id": row.get("id"), "demo": text, "check": c, "attempts": attempt + 1, "usage": usage}
            fails = [k for k in ("format_ok", "bullets_ok", "method_ok", "words_ok") if not c[k]]
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": f"That breaks these rules: {', '.join(fails)} "
                      f"(you used {c['words']} words; the limit is 60 — aim for 50. {c['n_bullets']} bullets, method '{c['method']}'). "
                      "The method name must be copied exactly as written in the abstract. Rewrite it."}]
        return {"key": row["key"], "error": "failed checks", "last": text, "check": c, "usage": usage}


async def main(n, source="book", out=None):
    rows = load_abstracts()
    by_key = {r["key"]: r for r in rows}
    splits = make_splits(rows)
    if source == "book":
        train = [by_key[k] for k in splits["train"] if k in by_key][:n]
    else:  # extra arXiv split, e.g. extra_rm (for the SFT data-scaling chart only)
        extra = {r["key"]: r for r in map(json.loads, (ROOT / "data/abstracts_extra.jsonl").read_text().splitlines())}
        train = [extra[k] for k in splits[source]][:n]
    client = anthropic.AsyncAnthropic()
    sem = asyncio.Semaphore(24)
    res = await asyncio.gather(*[one(client, sem, r) for r in train])
    ok = [r for r in res if "demo" in r]
    out = Path(out) if out else ROOT / "data/sft_demos_stage1.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in res))
    tin = sum(r.get("usage", {}).get("in", 0) for r in res); tout = sum(r.get("usage", {}).get("out", 0) for r in res)
    print(f"{len(ok)}/{len(res)} demos pass; first-try {sum(r['attempts'] == 1 for r in ok)}; "
          f"tokens in {tin} out {tout} (last attempt only) -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--source", default="book"); ap.add_argument("--out")
    a = ap.parse_args(); asyncio.run(main(a.n, a.source, a.out))
