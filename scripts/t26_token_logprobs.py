"""One answer, token by token: log π(y_t | x, y<t) under base, SFT-40, DPO and RLHF-gated.

Makes three formulas concrete on the InstructGPT abstract:
- log π(y|x) = Σ_t log π(y_t | x, y<t)   (the action is the whole completion)
- per-token log(π_RLHF / π_SFT)          (the KL term: which tokens did RL move?)
- the same log-ratio for DPO             (DPO's implicit reward is β · Σ of these)
Answers scored: RLHF-gated greedy and SFT-40 greedy (each under every model).
-> reports/t26_token_logprobs.md / .json
"""

import json

from shared.safety import guard

guard()

import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402

from shared.common import BASE_MODEL, ROOT, load_abstracts, write_report  # noqa: E402
from shared.lp import _ids  # noqa: E402

KEY = "ouyang2022training"
MODELS = {"base": None, "SFT-40": "runs/t05_sft_40", "DPO (DPOP)": "runs/t09_dpo_dpop_lr2e-06", "RLHF RM-gated": "runs/t11_rlhf_gated"}
abstract = next(r for r in load_abstracts() if r["key"] == KEY)["abstract"]
gal = {b["stage"]: b["text"] for b in json.loads((ROOT / "reports/t19_gallery.json").read_text())[KEY]}
ANSWERS = {"RLHF RM-gated answer": gal["RLHF RM-gated β=0.1"], "SFT-40 answer": gal["SFT-40"]}


def per_token(model, tok, answer):
    p, a = _ids(tok, abstract, answer)
    x = mx.array([p + a])
    logits = model(x[:, :-1]).astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tgt = mx.take_along_axis(lp, x[:, 1:, None], axis=-1)[0, :, 0]
    v = tgt[len(p) - 1:len(p) - 1 + len(a)]
    mx.eval(v)
    return [tok.decode([t]) for t in a], v.tolist()


out = {"key": KEY, "answers": {}}
for name, ad in MODELS.items():
    model, tok = load(BASE_MODEL, adapter_path=str(ROOT / ad) if ad else None)
    for aname, ans in ANSWERS.items():
        toks, lps = per_token(model, tok, ans)
        out["answers"].setdefault(aname, {"text": ans, "tokens": toks, "logprobs": {}})["logprobs"][name] = lps
    del model
    mx.clear_cache()

md = [f"# One answer, token by token ({KEY})\n"]
for aname, d in out["answers"].items():
    md.append(f"## {aname}\n| model | log π(y|x) (sum) | tokens | mean per token |\n|---|---|---|---|")
    for m, lps in d["logprobs"].items():
        md.append(f"| {m} | {sum(lps):.1f} | {len(lps)} | {sum(lps) / len(lps):.2f} |")
    rl, sft = d["logprobs"]["RLHF RM-gated"], d["logprobs"]["SFT-40"]
    ratio = sorted(zip(d["tokens"], [a - b for a, b in zip(rl, sft)]), key=lambda x: -abs(x[1]))[:10]
    md.append("\nTokens RLHF moved most vs SFT (log π_RLHF − log π_SFT): " + ", ".join(f"`{t!r}` {v:+.2f}" for t, v in ratio))
write_report("t26_token_logprobs", "\n".join(md), out)
print("\n".join(md))
