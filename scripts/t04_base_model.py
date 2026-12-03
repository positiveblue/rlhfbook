"""Test 4: does the base model fail the task? 20 raw prompts, no chat template.

Pass: under ~20% follow the format.
Also reports (for information only) the same prompts through the chat template,
since modern "base" checkpoints often have seen instruction data.
"""

from shared.safety import guard

guard()

from mlx_lm import batch_generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler

from shared.common import BASE_MODEL, fence, load_abstracts, write_report
from shared.task import check, raw_prompt, user_prompt

N = 20
rows = load_abstracts(N)
model, tok = load(BASE_MODEL)
sampler = make_sampler(temp=0.7, top_p=0.95)


def run(prompts):
    ids = [tok.encode(p) for p in prompts]
    return batch_generate(model, tok, ids, max_tokens=200, sampler=sampler).texts


def score(outs, truncate):
    res = []
    for o, r in zip(outs, rows):
        text = o.split("\n\n")[0] if truncate else o
        res.append(check(text, r["abstract"]))
    return res


raw_outs = run([raw_prompt(r["abstract"]) for r in rows])
chat_outs = run([
    tok.apply_chat_template([{"role": "user", "content": user_prompt(r["abstract"])}],
                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
    for r in rows
])

summary = {}
for name, outs in [("raw", raw_outs), ("chat_template", chat_outs)]:
    for trunc in (False, True):
        s = score(outs, trunc)
        key = f"{name}{'_truncated' if trunc else ''}"
        summary[key] = {
            "pass_rate": sum(x["pass"] for x in s) / N,
            **{k: sum(x[k] for x in s) / N for k in ("format_ok", "bullets_ok", "method_ok", "words_ok")},
            "mean_words": sum(x["words"] for x in s) / N,
        }

raw_pass = summary["raw"]["pass_rate"]
verdict = "PASS" if raw_pass < 0.2 else "FAIL"
md = [f"# Test 4 — base model ({BASE_MODEL})\n",
      f"**Verdict: {verdict}** — raw-prompt pass rate {raw_pass:.0%} (target < 20%).\n",
      "`truncated` = output cut at the first blank line (lenient: ignores rambling after an answer).\n",
      "| setting | pass | format | bullets | method | ≤60 words | mean words |",
      "|---|---|---|---|---|---|---|"]
for k, v in summary.items():
    md.append(f"| {k} | {v['pass_rate']:.0%} | {v['format_ok']:.0%} | {v['bullets_ok']:.0%} | "
              f"{v['method_ok']:.0%} | {v['words_ok']:.0%} | {v['mean_words']:.0f} |")
md.append(f"\n## Prompt (raw)\n{fence(raw_prompt(rows[0]['abstract']))}\n")
for i in range(4):
    md.append(f"## Sample {i} — {rows[i]['title']}\n**raw:** {check(raw_outs[i], rows[i]['abstract'])}\n"
              f"{fence(raw_outs[i])}\n**chat template:**\n{fence(chat_outs[i])}\n")

write_report("t04_base_model", "\n".join(md), {
    "summary": summary,
    "samples": [{"id": r["id"], "raw": a, "chat": b} for r, a, b in zip(rows, raw_outs, chat_outs)],
})
print(summary)
