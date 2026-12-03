"""Extra on-theme arXiv abstracts (not in the RLHF book) -> data/abstracts_extra.jsonl.

Used for reward-model pairs and RL prompts. Book papers (data/abstracts.jsonl) are excluded,
so the held-out book eval set stays clean. Topic queries ~ the book's chapters.
"""

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NS = {"a": "http://www.w3.org/2005/Atom"}
QUERIES = [
    '"reinforcement learning from human feedback"', '"preference optimization"', '"reward model" AND "language model"',
    '"direct preference optimization"', '"language model alignment"', '"instruction tuning"',
    '"LLM-as-a-judge"', '"reward hacking"', '"policy optimization" AND "large language models"',
    '"verifiable rewards"', '"chain-of-thought" AND reasoning', '"synthetic data" AND "language models"',
    '"constitutional AI" OR "AI feedback"', '"rejection sampling" AND "language model"', '"knowledge distillation" AND "language models"',
]
PER_QUERY = 200
clean = lambda s: re.sub(r"\s+", " ", s or "").strip()
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

book = [json.loads(l) for l in (ROOT / "data/abstracts.jsonl").read_text().splitlines()]
seen_ids = {r["id"] for r in book}
seen_titles = {norm(r["title"]) for r in book}
rows = []
for q in QUERIES:
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": f"all:{q} AND (cat:cs.CL OR cat:cs.LG OR cat:cs.AI)", "max_results": PER_QUERY,
         "sortBy": "relevance"})
    for wait in (3, 20, 60, 120):
        time.sleep(wait)
        try:
            xml = urllib.request.urlopen(url, timeout=120).read(); break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            print("retry", e, flush=True)
    else:
        continue
    n0 = len(rows)
    for e in ET.fromstring(xml).findall("a:entry", NS):
        aid = e.find("a:id", NS).text.rsplit("/abs/", 1)[-1].split("v")[0]
        title, abstract = clean(e.find("a:title", NS).text), clean(e.find("a:summary", NS).text)
        if aid in seen_ids or norm(title) in seen_titles or not 80 <= len(abstract.split()) <= 300:
            continue
        seen_ids.add(aid); seen_titles.add(norm(title))
        rows.append({"id": aid, "key": f"arxiv:{aid}", "title": title, "abstract": abstract, "query": q})
    print(f"{q}: +{len(rows) - n0}", flush=True)

(ROOT / "data/abstracts_extra.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"{len(rows)} extra abstracts -> data/abstracts_extra.jsonl")
