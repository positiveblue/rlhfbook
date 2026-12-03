"""RLHF book bibliography -> data/abstracts.jsonl with arXiv abstracts.

1. Parse data/raw/rlhfbook.bib (key, title, chapter of first appearance, arXiv id if present).
2. Fetch abstracts from the arXiv API: id_list batches for known ids, title search otherwise.
Entries without an arXiv match (books, blog posts, non-arXiv papers) are dropped.
Raw API responses are cached in data/raw/arxiv_cache/ so re-runs are free.
"""

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/raw/arxiv_cache"
CACHE.mkdir(parents=True, exist_ok=True)
NS = {"a": "http://www.w3.org/2005/Atom"}
clean = lambda s: re.sub(r"\s+", " ", s or "").strip()
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def parse_bib(text):
    chapter, out = None, []
    for block in re.split(r"\n(?=@|###)", text):
        if block.startswith("###"):
            m = re.search(r"chapter (\S+)\s*\(([^)]*)\)", block)
            chapter = f"{m.group(1)} {m.group(2)}" if m else clean(block.strip("# "))
            continue
        m = re.match(r"@(\w+)\{([^,]+),", block)
        if not m:
            continue
        get = lambda f: (re.search(rf"\b{f}\s*=\s*[{{\"](.+?)[}}\"]\s*,?\s*\n", block, re.S | re.I) or [None, ""])[1]
        title = clean(get("title").replace("{", "").replace("}", ""))
        arx = re.search(r"(\d{4}\.\d{4,5})", block)
        out.append({"key": m.group(2).strip(), "title": title, "year": get("year"),
                    "chapter": chapter, "arxiv": arx.group(1) if arx else None})
    return out


def api(params):
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
    f = CACHE / (hashlib.md5(url.encode()).hexdigest() + ".xml")
    if not f.exists():
        for wait in (3, 15, 60, 120):  # arXiv etiquette: >=3s between calls; back off on 429/503
            time.sleep(wait)
            try:
                f.write_bytes(urllib.request.urlopen(url, timeout=60).read()); break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as err:
                print(f"arXiv retry after {err}", flush=True)
        else:
            return []
    return [{
        "arxiv": e.find("a:id", NS).text.rsplit("/abs/", 1)[-1].split("v")[0],
        "title": clean(e.find("a:title", NS).text),
        "abstract": clean(e.find("a:summary", NS).text),
    } for e in ET.fromstring(f.read_bytes()).findall("a:entry", NS) if e.find("a:summary", NS) is not None]


def s2_match(title):
    """Semantic Scholar title match (covers non-arXiv papers, e.g. NeurIPS-only)."""
    url = ("https://api.semanticscholar.org/graph/v1/paper/search/match?"
           + urllib.parse.urlencode({"query": title, "fields": "title,abstract,externalIds"}))
    f = CACHE / ("s2_" + hashlib.md5(url.encode()).hexdigest() + ".json")
    if not f.exists():
        for wait in (2, 10, 30):
            time.sleep(wait)
            try:
                f.write_bytes(urllib.request.urlopen(url, timeout=60).read()); break
            except urllib.error.HTTPError as err:
                if err.code == 404:
                    f.write_text('{"data": []}'); break
                if err.code != 429:
                    return None
        else:
            return None
    data = (json.loads(f.read_text()).get("data") or [None])[0]
    if not data or not data.get("abstract"):
        return None
    if SequenceMatcher(None, norm(data["title"]), norm(title)).ratio() < 0.85:
        return None
    ids = data.get("externalIds") or {}
    return {"arxiv": ids.get("ArXiv") or f"s2:{data.get('paperId', '')}" or title,
            "title": clean(data["title"]), "abstract": clean(data["abstract"])}


entries = parse_bib((ROOT / "data/raw/rlhfbook.bib").read_text())
print(f"{len(entries)} bib entries, {sum(bool(e['arxiv']) for e in entries)} with arXiv id")

by_id = {}
ids = sorted({e["arxiv"] for e in entries if e["arxiv"]})
for i in range(0, len(ids), 50):
    for r in api({"id_list": ",".join(ids[i:i + 50]), "max_results": 50}):
        by_id[r["arxiv"]] = r

rows, missing = [], []
for e in entries:
    hit = by_id.get(e["arxiv"]) if e["arxiv"] else None
    if hit is None and e["title"]:
        q = norm(e["title"])[:200]
        cands = api({"search_query": f'ti:"{q}"', "max_results": 5}) if q else []
        best = max(cands, key=lambda c: SequenceMatcher(None, norm(c["title"]), norm(e["title"])).ratio(), default=None)
        if best and SequenceMatcher(None, norm(best["title"]), norm(e["title"])).ratio() > 0.85:
            hit = best
    if hit is None and e["title"]:
        hit = s2_match(e["title"])
    if hit:
        rows.append({"id": hit["arxiv"], "key": e["key"], "title": hit["title"], "year": e["year"],
                     "chapter": e["chapter"], "abstract": hit["abstract"]})
    else:
        missing.append(e["key"])

seen, uniq = set(), []
for r in rows:
    if r["id"] not in seen:
        seen.add(r["id"]); uniq.append(r)

(ROOT / "data/abstracts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in uniq))
(ROOT / "data/raw/rlhfbook_missing.txt").write_text("\n".join(missing))
print(f"{len(uniq)} abstracts -> data/abstracts.jsonl; {len(missing)} not found on arXiv")
