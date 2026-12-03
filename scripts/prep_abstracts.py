"""Parse arXiv API XML -> data/abstracts.jsonl (id, title, abstract)."""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NS = {"a": "http://www.w3.org/2005/Atom"}

rows = []
for e in ET.parse(ROOT / "data/raw/arxiv_300.xml").getroot().findall("a:entry", NS):
    clean = lambda s: re.sub(r"\s+", " ", s).strip()
    abstract = clean(e.find("a:summary", NS).text)
    if not 80 <= len(abstract.split()) <= 300:
        continue
    rows.append({
        "id": e.find("a:id", NS).text.rsplit("/", 1)[-1],
        "title": clean(e.find("a:title", NS).text),
        "abstract": abstract,
    })

out = ROOT / "data/abstracts.jsonl"
out.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"{len(rows)} abstracts -> {out}")
