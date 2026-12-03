"""Section 1 chart data: next-token probability bars for the act-0 prompt (InstructGPT abstract).

Base model on the raw prompt (a document completer) vs the SFT model on the chat prompt:
greedy path for 16 tokens, top-8 next tokens + probabilities at each step.
-> reports/t12_next_token.md / .json
"""

import json

from shared.safety import guard

guard()

import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402

from shared.common import BASE_MODEL, ROOT, fence, load_abstracts, write_report  # noqa: E402
from shared.task import raw_prompt, user_prompt  # noqa: E402

KEY, STEPS, TOPK = "ouyang2022training", 16, 8
row = {r["key"]: r for r in load_abstracts()}[KEY]


def bars(model, tok, ids):
    steps = []
    for _ in range(STEPS):
        logits = model(mx.array(ids)[None])[0, -1].astype(mx.float32)
        p = mx.softmax(logits)
        top = mx.argsort(-p)[:TOPK].tolist()
        steps.append({"chosen": tok.decode([top[0]]), "top": [{"token": tok.decode([t]), "p": p[t].item()} for t in top]})
        ids = ids + [top[0]]
        if top[0] in (248044, 248046):
            break
    return steps


out = {}
model, tok = load(BASE_MODEL)
out["base_raw"] = {"prompt_tail": raw_prompt(row["abstract"])[-200:], "steps": bars(model, tok, tok.encode(raw_prompt(row["abstract"])))}
del model
model, tok = load(str(ROOT / "models/qwen35-08b-sft40"))
x = tok.apply_chat_template([{"role": "user", "content": user_prompt(row["abstract"])}], tokenize=True,
                            add_generation_prompt=True, enable_thinking=False)
out["sft_chat"] = {"steps": bars(model, tok, x["input_ids"] if isinstance(x, dict) else list(x))}

md = [f"# Next-token bars — {row['title']}\n"]
for k, v in out.items():
    md.append(f"## {k}\ngreedy text: {fence(''.join(s['chosen'] for s in v['steps']))}")
    md += [f"- step {i}: " + ", ".join(f"{t['token']!r} {t['p']:.2f}" for t in s["top"][:5]) for i, s in enumerate(v["steps"][:8])]
write_report("t12_next_token", "\n".join(md), out)
print("\n".join(md))
