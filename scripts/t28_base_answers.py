"""Base-model answers on the 60 eval papers (chat template, greedy, 160 tokens — same settings as every other model),
for the elicitation check: does the base model already get the facts right, before any post-training?
-> reports/t28_base_answers.json (samples: key, greedy)  — then t18_flaw_audit_jev.py audits them.
"""

import json

from shared.safety import guard

guard()

from mlx_lm import batch_generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from shared.common import BASE_MODEL, ROOT, load_abstracts, write_report  # noqa: E402
from shared.task import check, user_prompt  # noqa: E402

book = {r["key"]: r for r in load_abstracts()}
ev = [book[k] for k in json.loads((ROOT / "data/splits.json").read_text())["eval"]]
model, tok = load(BASE_MODEL)
ids = [(lambda x: x["input_ids"] if isinstance(x, dict) else list(x))(tok.apply_chat_template(
    [{"role": "user", "content": user_prompt(r["abstract"])}], tokenize=True, add_generation_prompt=True, enable_thinking=False)) for r in ev]
outs = []
for s in range(0, len(ids), 12):
    outs += batch_generate(model, tok, ids[s:s + 12], max_tokens=160, sampler=make_sampler(temp=0.0)).texts
cs = [check(o, r["abstract"], r["key"]) for o, r in zip(outs, ev)]
md = f"# Base model (chat template) on the 60 eval papers\n\nformat pass {sum(c['pass'] for c in cs) / len(cs):.0%}, " \
     f"mean words {sum(c['words'] for c in cs) / len(cs):.0f}"
write_report("t28_base_answers", md, {"samples": [{"key": r["key"], "greedy": o} for r, o in zip(ev, outs)]})
print(md)
