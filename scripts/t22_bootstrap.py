"""Bootstrap 95% intervals over the 60 eval papers (resample papers with replacement, 10k times).

- Per model: Haiku win rate vs SFT-40 (per paper 0 / 0.5 / 1 from the two-order judge), greedy checker pass,
  mean RM score, and factual-error rate from both flaw audits (Haiku, Jev).
- Paired differences on the same papers for the comparisons the talk makes (e.g. RLHF-gated vs DPO):
  the interval of the difference, and the share of resamples where the sign flips.
- Best-of-16 kept only its total win rate (no per-paper verdicts): normal approximation, marked "approx".
CPU only, no API calls. -> reports/t22_bootstrap.md / .json
"""

import json
import random

from shared.common import ROOT, load_abstracts, write_report
from shared.task import check

B, SEED = 10_000, 0
book = {r["key"]: r for r in load_abstracts()}
eval_keys = json.loads((ROOT / "data/splits.json").read_text())["eval"]
R = lambda f: json.loads((ROOT / f"reports/{f}.json").read_text())
win = lambda v: (v[0] == "A") * 0.5 + (v[1] == "A") * 0.5

# name -> (report, answer field)
RUNS = {
    "DPO (DPOP)": ("t09_dpo_dpop_lr2e-06", "new"),
    "GRPO checker β=0 (hacked)": ("t08_reward_hack", "grpo"),
    "GRPO checker β=0.01": ("t11_rlhf_ckr_b0.01", "new"),
    "GRPO checker β=0.03": ("t11_rlhf_ckr_b0.03", "new"),
    "GRPO checker β=0.1": ("t08b_reward_hack_kl0.1", "grpo"),
    "GRPO checker β=0.3": ("t11_rlhf_ckr_b0.3", "new"),
    "RLHF RM β=0.1 (ungated)": ("t11_rlhf", "new"),
    "RLHF RM β=0.3": ("t11_rlhf_rm_b0.3", "new"),
    "RLHF RM-gated β=0.1": ("t11_rlhf_gated", "new"),
    "gated, group of 4": ("t11_rlhf_gated_g4", "new"),
    "gated, no std scaling": ("t11_rlhf_gated_nostd", "new"),
    "gated, no KL (β=0)": ("t11_rlhf_gated_b0", "new"),
    "gated, no baseline": ("t11_rlhf_gated_nobaseline", "new"),
}
per = {}  # model -> metric -> {key: value}
sft = {s["key"]: s["greedy"] for s in R("t05_sft_room_40")["samples"]}
per["SFT-40"] = {"pass": {k: float(check(sft[k], book[k]["abstract"], k)["pass"]) for k in eval_keys}}
for name, (rep, field) in RUNS.items():
    S = {s["key"]: s for s in R(rep)["samples"]}
    m = {"haiku_win": {k: win(S[k]["judge"]) for k in eval_keys},
         "pass": {k: float(check(S[k][field], book[k]["abstract"], k)["pass"]) for k in eval_keys}}
    if "rm_new" in S[eval_keys[0]]:
        m["rm"] = {k: S[k]["rm_new"] for k in eval_keys}
        per["SFT-40"].setdefault("rm", {k: S[k]["rm_sft"] for k in eval_keys})
    per[name] = m

AUDIT_NAMES = {"SFT-40": "SFT-40", "DPO (DPOP)": "DPO (DPOP)", "GRPO checker β=0 (hacked)": "GRPO checker β=0 (hacked)",
               "GRPO checker β=0.1": "GRPO checker β=0.1", "RLHF RM β=0.3": "RLHF RM β=0.3",
               "RLHF RM-gated β=0.1": "RLHF RM-gated β=0.1", "Best-of-16 (RM)": "Best-of-16 (RM)"}
ha, jv = R("t18_flaw_audit")["tags"], R("t18_flaw_audit_jev")["tags"]
for name, an in AUDIT_NAMES.items():
    if all(f"{an}|{k}" in ha for k in eval_keys):
        per.setdefault(name, {})["factual_error_haiku"] = {k: float(bool(ha[f"{an}|{k}"]["factual_error"])) for k in eval_keys}
    if all(f"{an}|{k}" in jv for k in eval_keys):
        per.setdefault(name, {})["factual_error_jev"] = {k: float(jv[f"{an}|{k}"]["supported"] <= 0.5) for k in eval_keys}

rng = random.Random(SEED)
idx = [[rng.randrange(len(eval_keys)) for _ in eval_keys] for _ in range(B)]


def boot(vals):
    """vals: list aligned with eval_keys -> (mean, lo, hi)."""
    means = sorted(sum(vals[i] for i in ix) / len(ix) for ix in idx)
    return sum(vals) / len(vals), means[int(0.025 * B)], means[int(0.975 * B)]


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    means = sorted(sum(d[i] for i in ix) / len(ix) for ix in idx)
    m = sum(d) / len(d)
    flip = sum((x <= 0) if m > 0 else (x >= 0) for x in means) / B
    return m, means[int(0.025 * B)], means[int(0.975 * B)], flip


vec = lambda name, metric: [per[name][metric][k] for k in eval_keys]
out = {"models": {}, "paired": {}}
for name, ms in per.items():
    out["models"][name] = {metric: dict(zip(("mean", "lo", "hi"), boot(vec(name, metric)))) for metric in ms}
bon = next(r for r in R("t14_best_of_n")["rows"] if r["n"] == 16)["judge_win_vs_sft_greedy"]
se = (bon * (1 - bon) / len(eval_keys)) ** 0.5
out["models"].setdefault("Best-of-16 (RM)", {})["haiku_win"] = {"mean": bon, "lo": bon - 1.96 * se, "hi": bon + 1.96 * se, "approx": True}

COMPARE = [("RLHF RM-gated β=0.1", "DPO (DPOP)", "haiku_win"),
           ("RLHF RM-gated β=0.1", "GRPO checker β=0.1", "haiku_win"),
           ("RLHF RM-gated β=0.1", "RLHF RM β=0.1 (ungated)", "haiku_win"),
           ("RLHF RM-gated β=0.1", "gated, group of 4", "haiku_win"),
           ("RLHF RM-gated β=0.1", "gated, no std scaling", "haiku_win"),
           ("RLHF RM-gated β=0.1", "gated, no KL (β=0)", "haiku_win"),
           ("RLHF RM-gated β=0.1", "gated, no baseline", "haiku_win"),
           ("GRPO checker β=0.1", "GRPO checker β=0 (hacked)", "haiku_win"),
           ("RLHF RM-gated β=0.1", "SFT-40", "pass"),
           ("DPO (DPOP)", "SFT-40", "factual_error_haiku"),
           ("RLHF RM-gated β=0.1", "SFT-40", "factual_error_haiku"),
           ("RLHF RM-gated β=0.1", "DPO (DPOP)", "factual_error_haiku"),
           ("DPO (DPOP)", "SFT-40", "factual_error_jev"),
           ("RLHF RM-gated β=0.1", "SFT-40", "factual_error_jev"),
           ("RLHF RM-gated β=0.1", "DPO (DPOP)", "factual_error_jev")]
for a, b, metric in COMPARE:
    out["paired"][f"{a} − {b} [{metric}]"] = dict(zip(("diff", "lo", "hi", "sign_flip_share"), paired(vec(a, metric), vec(b, metric))))
# vs SFT on Haiku win is a one-sample test against 0.5 (SFT vs itself)
for name in per:
    if "haiku_win" in per[name]:
        out["paired"][f"{name} − SFT-40 [haiku_win]"] = dict(zip(("diff", "lo", "hi", "sign_flip_share"),
                                                                 paired(vec(name, "haiku_win"), [0.5] * len(eval_keys))))

pct = lambda r: f"{r['mean']:.0%} [{r['lo']:.0%}, {r['hi']:.0%}]" + (" approx" if r.get("approx") else "")
num = lambda r: f"{r['mean']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"
cell = lambda m, k, f: f(out["models"][m][k]) if k in out["models"].get(m, {}) else "—"
md = [f"# Bootstrap 95% intervals (60 eval papers, {B:,} resamples of papers)\n",
      "| model | Haiku prefers over SFT | checker pass (greedy) | mean RM score | factual error (Haiku) | factual error (Jev) |",
      "|---|---|---|---|---|---|"]
for m in ["SFT-40", "Best-of-16 (RM)"] + list(RUNS):
    md.append(f"| {m} | {cell(m, 'haiku_win', pct)} | {cell(m, 'pass', pct)} | {cell(m, 'rm', num)} | "
              f"{cell(m, 'factual_error_haiku', pct)} | {cell(m, 'factual_error_jev', pct)} |")
md += ["\n## Paired differences (same papers)", "If the interval excludes 0 the difference is solid; "
       "'sign flips' = share of resamples where the difference has the other sign.\n",
       "| comparison | difference | 95% interval | sign flips |", "|---|---|---|---|"]
for k, r in out["paired"].items():
    md.append(f"| {k} | {r['diff']:+.0%} | [{r['lo']:+.0%}, {r['hi']:+.0%}] | {r['sign_flip_share']:.1%} |")
write_report("t22_bootstrap", "\n".join(md), out)
print("\n".join(md))
