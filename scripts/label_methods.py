"""Label each abstract's key method once with Claude Haiku 5.5 -> data/methods.json {key: [aliases]}.

The checker then requires the named method to match one of these aliases (not just any phrase
from the abstract), so "Key method: supervised learning" for InstructGPT fails.
Usage: python label_methods.py [abstracts.jsonl ...]   (default: book + extra)
"""

import asyncio
import json
import re
import sys
from pathlib import Path

import anthropic

from shared.common import ROOT

MODEL = "claude-haiku-5-5"
PROMPT = """Here is an ML paper abstract. What is the paper's key method or contribution, by name?
Give the name exactly as written in the abstract, plus any other forms the abstract uses for it
(acronym, full name). If the paper has no named method, give the shortest phrase from the abstract
that names what it proposes. Answer with JSON only: {{"aliases": ["...", "..."]}}

Title: {title}
Abstract: {abstract}"""


async def one(client, sem, r):
    async with sem:
        for _ in range(3):
            try:
                m = await client.messages.create(model=MODEL, max_tokens=1000, output_config={"effort": "low"},
                                                 messages=[{"role": "user", "content": PROMPT.format(**r)}])
            except anthropic.RateLimitError:
                await asyncio.sleep(20); continue
            except anthropic.APIStatusError as e:
                return r["key"], None, str(e.status_code)
            text = "".join(b.text for b in m.content if b.type == "text")
            j = re.search(r"\{.*\}", text, re.S)
            try:
                aliases = [a for a in json.loads(j.group(0))["aliases"] if a.strip()]
                return r["key"], aliases, None
            except Exception:
                continue
        return r["key"], None, "unparseable"


async def main(files):
    out = ROOT / "data/methods.json"
    done = json.loads(out.read_text()) if out.exists() else {}
    rows = [json.loads(l) for f in files for l in Path(f).read_text().splitlines()]
    todo = [r for r in rows if r["key"] not in done]
    client, sem = anthropic.AsyncAnthropic(), asyncio.Semaphore(8)
    res = await asyncio.gather(*[one(client, sem, r) for r in todo])
    errs = [(k, e) for k, a, e in res if e]
    done.update({k: a for k, a, e in res if a})
    out.write_text(json.dumps(done, indent=1))
    print(f"labelled {len(todo) - len(errs)}/{len(todo)} new; total {len(done)}; errors {errs[:5]}")


if __name__ == "__main__":
    files = sys.argv[1:] or [ROOT / "data/abstracts.jsonl"] + ([ROOT / "data/abstracts_extra.jsonl"]
                                                                if (ROOT / "data/abstracts_extra.jsonl").exists() else [])
    asyncio.run(main(files))
