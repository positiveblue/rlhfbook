"""Sample answer pairs from the SFT model for preference labelling.

python make_pairs.py --split book_unused --n 30 --out data/pairs_t06.jsonl
python make_pairs.py --split extra_rm --n 1500 --out data/pairs_rm.jsonl   # Stage 2 reward-model pairs
For each abstract: 4 samples at temp 1.0, keep 2 distinct ones (A/B order randomised); all
distinct samples are kept in `cands`. Appends as it goes and skips abstracts already in --out.
"""

import argparse
import json
import random
import time
from pathlib import Path

from shared.safety import guard

guard()

from mlx_lm import batch_generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from shared.common import BASE_MODEL, ROOT, load_abstracts  # noqa: E402
from shared.task import check, user_prompt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default=str(ROOT / "runs/t05_sft_40"))
ap.add_argument("--split", default="book_unused")
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--out", default=str(ROOT / "data/pairs_t06.jsonl"))
a = ap.parse_args()

rng = random.Random(0)
book = {r["key"]: r for r in load_abstracts()}
if a.split == "book_unused":
    splits = json.loads((ROOT / "data/splits.json").read_text())
    used = {json.loads(l)["key"] for l in (ROOT / "data/sft_demos_stage1.jsonl").read_text().splitlines()}
    rows = [book[k] for k in splits["train"] if k not in used]
else:
    extra = {r["key"]: r for r in map(json.loads, (ROOT / "data/abstracts_extra.jsonl").read_text().splitlines())}
    rows = [extra[k] for k in json.loads((ROOT / "data/splits.json").read_text())[a.split]]
rng.shuffle(rows)
rows = rows[:a.n]
out = Path(a.out)
done = {json.loads(l)["key"] for l in out.read_text().splitlines()} if out.exists() else set()
rows = [r for r in rows if r["key"] not in done]
print(f"{len(done)} done, {len(rows)} to go", flush=True)

model, tok = load(BASE_MODEL, adapter_path=a.adapter)


def ids(r):
    x = tok.apply_chat_template([{"role": "user", "content": user_prompt(r["abstract"])}],
                                tokenize=True, add_generation_prompt=True, enable_thinking=False)
    return x["input_ids"] if isinstance(x, dict) else list(x)


n_new, t0 = 0, time.perf_counter()
for s in range(0, len(rows), 8):  # 8 prompts x k samples per batch
    chunk = rows[s:s + 8]
    outs = batch_generate(model, tok, [ids(r) for r in chunk for _ in range(a.k)], max_tokens=160,
                          sampler=make_sampler(temp=1.0)).texts
    pairs = []
    for i, r in enumerate(chunk):
        cands = list(dict.fromkeys(o.strip() for o in outs[i * a.k:(i + 1) * a.k]))
        if len(cands) < 2:
            continue
        x, y = rng.sample(cands, 2)
        pairs.append({"pair_id": f"{a.split}:{r['key']}", "key": r["key"], "title": r["title"],
                      "abstract": r["abstract"], "A": x, "B": y, "cands": cands,
                      "check_A": check(x, r["abstract"], r["key"]), "check_B": check(y, r["abstract"], r["key"])})

    with out.open("a") as fh:
        fh.write("".join(json.dumps(p) + "\n" for p in pairs))
    n_new += len(pairs)
    print(f"{s + len(chunk)}/{len(rows)} abstracts, {n_new} pairs, {time.perf_counter() - t0:.0f}s", flush=True)
