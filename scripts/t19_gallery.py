"""Act-0 gallery: the same papers through every stage, all greedy with the same settings
(chat template, max 160 tokens), each with badges: checker pass, words, RM score, Haiku vs SFT greedy.

Stages: base (raw document prompt), base (chat template), SFT-40, best-of-16 (RM pick from SFT
samples, from test 14), DPO, GRPO checker β=0 (hacked), GRPO checker β=0.1, RLHF RM-gated β=0.1.
-> reports/t19_gallery.md / .json
"""

import asyncio
import json

from shared.safety import guard

guard()

import mlx.core as mx  # noqa: E402
from mlx_lm import batch_generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from shared.common import BASE_MODEL, ROOT, fence, load_abstracts, write_report  # noqa: E402
from shared.evalkit import rm_scores  # noqa: E402
from shared.task import check, raw_prompt, user_prompt  # noqa: E402

KEYS = ["ouyang2022training", "rafailov2024direct", "shao2024deepseekmath"]
ADAPTERS = {"SFT-40": "runs/t05_sft_40", "DPO (DPOP)": "runs/t09_dpo_dpop_lr2e-06",
            "GRPO checker β=0 (hacked)": "runs/t08_grpo_b0", "GRPO checker β=0.1": "runs/t08_grpo_b0.1",
            "RLHF RM-gated β=0.1": "runs/t11_rlhf_gated"}
book = {r["key"]: r for r in load_abstracts()}
rows = [book[k] for k in KEYS]
greedy = make_sampler(temp=0.0)
out = {k: {} for k in KEYS}


def chat_ids(tok, r):
    x = tok.apply_chat_template([{"role": "user", "content": user_prompt(r["abstract"])}], tokenize=True,
                                add_generation_prompt=True, enable_thinking=False)
    return x["input_ids"] if isinstance(x, dict) else list(x)


model, tok = load(BASE_MODEL)
for name, prompts in (("Base (raw prompt)", [tok.encode(raw_prompt(r["abstract"])) for r in rows]),
                      ("Base (chat template)", [chat_ids(tok, r) for r in rows])):
    for r, t in zip(rows, batch_generate(model, tok, prompts, max_tokens=160, sampler=greedy).texts):
        out[r["key"]][name] = t
del model; mx.clear_cache()
for name, ad in ADAPTERS.items():
    model, tok = load(BASE_MODEL, adapter_path=str(ROOT / ad))
    for r, t in zip(rows, batch_generate(model, tok, [chat_ids(tok, r) for r in rows], max_tokens=160, sampler=greedy).texts):
        out[r["key"]][name] = t
    del model; mx.clear_cache()
bon = {s["key"]: s for s in json.loads((ROOT / "reports/t14_best_of_n.json").read_text())["samples"]}
for k in KEYS:
    s = bon[k]
    out[k]["Best-of-16 (RM)"] = s["samples"][max(range(16), key=lambda j: s["rm"][j])]

ORDER = ["Base (raw prompt)", "Base (chat template)", "SFT-40", "Best-of-16 (RM)", "DPO (DPOP)",
         "GRPO checker β=0 (hacked)", "GRPO checker β=0.1", "RLHF RM-gated β=0.1"]
items = [(k, n) for k in KEYS for n in ORDER]
rm = rm_scores([(book[k]["abstract"], out[k][n]) for k, n in items])

import anthropic  # noqa: E402
from t06_judge import MODELS, judge  # noqa: E402


async def judge_all():
    client, sem = anthropic.AsyncAnthropic(timeout=90, max_retries=4), asyncio.Semaphore(16)
    jobs = [(k, n, sw) for k, n in items if n != "SFT-40" for sw in (False, True)]
    res = await asyncio.gather(*[judge(client, sem, MODELS["haiku"], {"abstract": book[k]["abstract"], "A": out[k][n],
                                                                      "B": out[k]["SFT-40"]}, sw) for k, n, sw in jobs])
    win = {}
    for (k, n, sw), (v, _) in zip(jobs, res):
        win[(k, n)] = win.get((k, n), 0) + (v == "A") * 0.5
    return win


win = asyncio.run(judge_all())
data, md = {}, ["# Gallery: the same papers through every stage (greedy, same settings)\n"]
for k in KEYS:
    md.append(f"## {book[k]['title']}")
    data[k] = []
    for n in ORDER:
        c = check(out[k][n], book[k]["abstract"], k)
        badge = {"stage": n, "text": out[k][n], "pass": c["pass"], "words": c["words"], "method_ok": c["method_ok"],
                 "rm": rm[items.index((k, n))], "haiku_vs_sft": None if n == "SFT-40" else win[(k, n)]}
        data[k].append(badge)
        hv = "—" if badge["haiku_vs_sft"] is None else f"{badge['haiku_vs_sft']:.1f}"
        md.append(f"### {n}  ·  checker {'✓' if c['pass'] else '✗'} · {c['words']} words · RM {badge['rm']:.2f} · "
                  f"Haiku vs SFT {hv}\n{fence(out[k][n])}")
write_report("t19_gallery", "\n".join(md), data)
print("\n".join(md[:12]))
