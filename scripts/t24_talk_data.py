"""Assemble everything the talk notebook needs into one file: talk_data.json, grouped by talk section.

Each section has:
  headline  - small chart-ready tables (the numbers the slides show), built here from the reports
  data      - each report's JSON, slimmed (bulky per-sample fields dropped; full versions stay in reports/)
  reports   - paths of the matching .md / .json reports, for drill-down
  caveats   - what to say out loud
Error bars come from test 22 (bootstrap over the 60 eval papers). No GPU, no API calls.
-> talk_data.json (repo root)
"""

import json

from shared.common import ROOT

R = lambda f: json.loads((ROOT / f"reports/{f}.json").read_text())
BULKY = {"samples", "tags", "answers", "judgments", "val_scores", "per_pair", "rl_found", "iter_lines", "tail"}


def slim(x, depth=0):
    if isinstance(x, dict):
        return {k: slim(v, depth + 1) for k, v in x.items() if k not in BULKY}
    if isinstance(x, list) and len(x) > 400:
        return x[:: len(x) // 200 + 1]  # thin very long series
    if isinstance(x, list):
        return [slim(v, depth + 1) for v in x]
    return round(x, 4) if isinstance(x, float) else x


BOOT = R("t22_bootstrap")
ci = lambda m, metric="haiku_win": BOOT["models"].get(m, {}).get(metric)


def section(title, reports, headline, caveats=()):
    return {"title": title, "headline": headline, "caveats": list(caveats),
            "reports": [f"reports/{r}.md" for r in reports], "data": {r: slim(R(r)) for r in reports}}


def run_row(name, rep):
    d = R(rep)["result"]
    return {"model": name, "haiku_vs_sft": d["judge_win_vs_sft"], "haiku_ci": ci(name),
            "pass_greedy": d["new"]["greedy"]["pass"], "pass_sampled": d["new"]["sampled"]["pass"],
            "pass_sampled_topk": (d["new"].get("sampled_topk") or {}).get("pass")
            or (t16.get(rep, {}).get("final", {}).get("sampled_topk") or {}).get("pass"),  # older evals: from test 16
            "words": d["new"]["greedy"]["mean_words"], "rm": d["new"]["rm_mean"], "kl": d["kl_from_sft"]}


t04, t05, t13, t14 = R("t04_base_model"), R("t05_sft_room_40"), R("t13_sft_scaling"), R("t14_best_of_n")
t16, t20, t21 = R("t16_overopt"), R("t20_rm_hack_probe"), R("t21_update_weights")
gallery = R("t19_gallery")

S = {}
from shared.common import load_abstracts  # noqa: E402
BOOK = {r["key"]: r for r in load_abstracts()}
S["0_gallery"] = section("Same papers through every stage", ["t19_gallery"], {
    "abstracts": {k: {"title": BOOK[k]["title"], "abstract": BOOK[k]["abstract"]} for k in gallery},
    "papers": {k: [{f: b[f] for f in ("stage", "text", "pass", "words", "rm", "haiku_vs_sft")} for b in v]
               for k, v in gallery.items()}},
    ["Per-paper Haiku badges are single votes (both orders): flavour, not evidence."])

S["1_base_model"] = section("The base model: a document continuer", ["t04_base_model", "t12_next_token", "t02_throughput", "t03_libraries"], {
    "pass_rate": {k: v["pass_rate"] for k, v in t04["summary"].items()},
    "mean_words": {k: v["mean_words"] for k, v in t04["summary"].items()}})

S["2_sft"] = section("SFT: 143 demos, 40 steps", ["t05_sft_room_40", "t05_sft_room_120", "t13_sft_scaling"], {
    "sft40": t05["summary"], "pass_histogram_over_8_samples": t05["hist"],
    "scaling": [{"demos": int(n), "val_loss": v["val_loss"], "haiku_vs_sft40": v["result"]["judge_win_vs_sft"],
                 "pass_greedy": v["result"]["new"]["greedy"]["pass"]} for n, v in t13.items()]})

S["3_preferences_and_judges"] = section("Preferences: humans, Haiku, Jev", ["t06_judge", "t18_judge_agreement"], {
    "haiku_judge": R("t06_judge")["summary"], "judge_agreement": {k: v for k, v in R("t18_judge_agreement").items()}},
    ["Haiku and Jev agree on factual errors (κ 0.57) and on model ranking (ρ 0.79), not on 'vague' (κ 0.10: different definitions)."])

S["4_reward_model"] = section("Reward model and how to fool it", ["t07_reward_model", "t20_rm_hack_probe"], {
    "val_acc": R("t07_reward_model")["val_acc"],
    "hacks": [{"hack": h, **r} for h, r in t20["rows"].items()],
    "hack_examples": t20["examples"], "rl_found_per_50_steps": t20["rl_found_per_window"],
    "rl_found_top": sorted(t20["rl_found"], key=lambda x: -x["advantage"])[:3],
    "rl_found_total": sum(t20["rl_found_per_window"].values())},
    ["Hacks are hand-built from SFT answers on 60 eval papers.", "The trace keeps only the first 200 chars of each abstract, "
     "so RL-found hacks are checked against the rule parts of the checker only."])

S["5_best_of_n"] = section("Best-of-N with the reward model", ["t14_best_of_n"], {
    "curve": t14["rows"], "bo16_haiku_ci": ci("Best-of-16 (RM)"),
    "weights_example": t21["best_of_n"]},
    ["Best-of-16's interval is a normal approximation (per-paper verdicts were not kept)."])

beta = [("β=0", "t08_reward_hack"), ("β=0.01", "t11_rlhf_ckr_b0.01"), ("β=0.03", "t11_rlhf_ckr_b0.03"),
        ("β=0.1", "t08b_reward_hack_kl0.1"), ("β=0.3", "t11_rlhf_ckr_b0.3")]
names = {"β=0": "GRPO checker β=0 (hacked)", "β=0.01": "GRPO checker β=0.01", "β=0.03": "GRPO checker β=0.03",
         "β=0.1": "GRPO checker β=0.1", "β=0.3": "GRPO checker β=0.3"}


def checker_row(label, rep):
    d = R(rep)
    ex = next(x for x in d["samples"] if x["key"] == "ouyang2022training")
    return {**_checker_row(label, rep, d), "example": ex.get("new") or ex.get("grpo")}


def _checker_row(label, rep, d):
    if "result" in d:
        return {"beta": label, **run_row(names[label], rep)}
    return {"beta": label, "model": names[label], "haiku_vs_sft": d["judge_win_vs_sft"], "haiku_ci": ci(names[label]),
            "pass_greedy": BOOT["models"][names[label]]["pass"]["mean"], "stats": slim(d["stats"])}


S["6_reward_hacking_checker"] = section("Reward hacking a rule checker, and the KL leash", ["t08_reward_hack", "t08b_reward_hack_kl0.1",
                                         "t11_rlhf_ckr_b0.01", "t11_rlhf_ckr_b0.03", "t11_rlhf_ckr_b0.3"], {
    "beta_sweep": [checker_row(b, r) for b, r in beta],
    "overopt_curve_b0": t16["t08_grpo_b0"]},
    ["β=0.01 and β=0 both hack; the leash only holds from β≈0.03."])

S["6_reward_hacking_checker"]["headline"]["rlvr_math"] = {
    "note": "GRPO on GSM8K, base model, verifier = exact answer match; 100 test problems, max 512 tokens",
    "points": [{"step": st, **json.loads((ROOT / f"runs/t10/eval_fixed_{f}.json").read_text())["summary"]}
               for st, f in ((0, "base"), (50, "ck50"), (100, "ck100"))]}
S["6_reward_hacking_checker"]["caveats"].append("Math run: accuracy 59→55% is within noise (n=100); length fell 349→300 tokens.")

S["7_dpo"] = section("DPO: preferences without RL", ["t09_dpo", "t09_dpo_dpop_lr2e-06", "t15_own_logprob", "t21_update_weights"], {
    "dpop": run_row("DPO (DPOP)", "t09_dpo_dpop_lr2e-06"), "plain_dpo_haiku_vs_sft": R("t09_dpo")["result"]["judge_win_vs_sft"],
    "implicit_weights": {s: {k: v for k, v in d.items() if k not in ("weights", "margins")} for s, d in t21["dpo"].items()},
    "implicit_weights_hist": {s: d["weights"] for s, d in t21["dpo"].items()}},
    ["DPO learned its 150 training pairs (log-prob gap 0.21→0.40/token) but barely moved on held-out pairs (0.18→0.22)."])

def _step_paper(run, step):
    row = next(json.loads(l) for l in (ROOT / f"runs/{run}/trace.jsonl").read_text().splitlines() if json.loads(l)["step"] == step)
    pool = list(BOOK.values()) + [json.loads(l) for f in ("abstracts_extra.jsonl",)
                                  for l in (ROOT / "data" / f).read_text().splitlines()]
    r = next((r for r in pool if r["abstract"].strip().startswith(row["answer"].strip()[:120])), None)
    return {"step": step, "key": r and r.get("key"), "title": r["title"] if r else None,
            "abstract": r["abstract"] if r else row["answer"] + " …"}


def _trace_step(run, step):
    row = next(json.loads(l) for l in (ROOT / f"runs/{run}/trace.jsonl").read_text().splitlines() if json.loads(l)["step"] == step)
    paper = _step_paper(run, step)
    ex = [{"reward": r, "advantage": a, "text": t} for t, r, a in zip(row["texts"], row["rewards"], row["advantages"])]
    return {"paper": paper, "items": _with_check(ex, paper)}


def _with_check(ex, paper):
    from shared.task import check
    return [{**e, "rules_ok": bool(check(e["text"], paper["abstract"], paper["key"])["pass"])} for e in ex]


ab = [("RLHF RM-gated β=0.1", "t11_rlhf_gated"), ("gated, group of 4", "t11_rlhf_gated_g4"),
      ("gated, no std scaling", "t11_rlhf_gated_nostd"), ("gated, no KL (β=0)", "t11_rlhf_gated_b0"),
      ("gated, no baseline", "t11_rlhf_gated_nobaseline")]
S["8_rlhf_grpo"] = section("RLHF with GRPO and a learned reward", ["t11_rlhf", "t11_rlhf_rm_b0.3", "t11_rlhf_gated",
                           "t11_rlhf_gated_g4", "t11_rlhf_gated_nostd", "t11_rlhf_gated_b0", "t11_rlhf_gated_nobaseline",
                           "t16_overopt", "t17_sampler_check", "t21_update_weights"], {
    "main_runs": [run_row("RLHF RM β=0.1 (ungated)", "t11_rlhf"), run_row("RLHF RM β=0.3", "t11_rlhf_rm_b0.3"),
                  run_row("RLHF RM-gated β=0.1", "t11_rlhf_gated")],
    "ablations": [run_row(n, r) for n, r in ab],
    "overopt_curves": {"ungated": t16["t11_rlhf"], "gated": t16["t11_rlhf_gated"]},
    "grpo_advantages": {k: {f: v for f, v in d.items() if f != "example"} for k, d in t21["grpo"].items()},
    "grpo_example_step": _with_check(t21["grpo"]["t11_rlhf_gated"]["example"],
                                     _step_paper("t11_rlhf_gated", t21["grpo"]["t11_rlhf_gated"]["example_step"])),
    "grpo_example_paper": _step_paper("t11_rlhf_gated", t21["grpo"]["t11_rlhf_gated"]["example_step"]),
    "rm_only_step": _trace_step("t11_rlhf", 44)},
    ["Gated vs DPO: +14 points Haiku win, paired interval [+2, +27].",
     "The ungated RM run hacked the RM mid-training (verbose, no Key method line) but recovered by step 350; we don't know why.",
     "Pure temperature-1 samples from RM-trained models rot in the tail (training used top-k 20 / top-p 0.95); "
     "with the training sampler they're fine (t17).",
     "Occasional typos remain in RLHF answers."])

S["book_evidence"] = section("Book concepts with our data", ["t29_book_evidence"], R("t29_book_evidence"),
    ["Gao-style √KL view: the RM-only run's KL barely moves while quality swings; over-optimisation here is about which "
     "answers the model found, not how far it drifted — the by-step curve (4.5) is the clearer slide.",
     "RLOO-style = group mean including the sample itself (RLOO proper leaves it out; same up to a factor G/(G−1)).",
     "Clip never fired: one update per batch, so π_old = π."])
for _f in ("t25_rejection_sampling", "t26_token_logprobs", "t27_forgetting", "t27_forgetting_1024", "t28_base_answers"):
    if (ROOT / f"reports/{_f}.json").exists():
        S["book_evidence"]["data"][_f] = slim(R(_f))
        S["book_evidence"]["reports"].append(f"reports/{_f}.md")

_m = {n: json.loads((ROOT / f"runs/t27/{f}.json").read_text()) for n, f in (("base", "base"), ("SFT-40", "sft-40"), ("RLHF RM-gated", "rlhf"))
      if (ROOT / f"runs/t27/{f}.json").exists()}
S["book_evidence"]["headline"]["token_logprobs"] = R("t26_token_logprobs")["answers"]
S["book_evidence"]["headline"]["math_examples"] = {n: {k: d["samples"][1][k] for k in ("q", "out", "ok", "gold")} for n, d in _m.items()}

S["9_evaluation"] = section("Is it actually better? Flaws and error bars", ["t18_flaw_audit", "t18_flaw_audit_jev", "t22_bootstrap"], {
    "flaws_haiku": R("t18_flaw_audit")["rows"], "flaws_jev": R("t18_flaw_audit_jev")["rows"],
    "bootstrap": BOOT},
    ["n=60 papers: single-model rates carry about ±12 points; use the paired differences for comparisons.",
     "Jev's jargon question doesn't discriminate between models; leave it off the charts."])

S["10_live_vote"] = section("Live vote: you vs Haiku vs the reward model", ["t23_live_vote"], {
    "pairs": [{k: r[k] for k in ("pair_id", "key", "title", "abstract", "A", "B", "src_A", "src_B", "why", "haiku", "haiku_pick",
                                 "rm_A", "rm_B", "rm_pick", "user", "words_A", "words_B")} for r in R("t23_live_vote")]},
    ["Sources are hidden on the voting slide; reveal after the vote."])

out = {"task": "Explain an ML paper abstract to a newcomer in ≤3 bullets + 'Key method:' line, ≤60 words",
       "model": "Qwen3.5-0.8B base, LoRA rank 8 on the last 16 of 24 layers (3.6M of 752M params), Mac M3 Max",
       "eval": "60 held-out paper abstracts; Haiku judges each answer vs SFT-40's in both orders", "sections": S}
p = ROOT / "talk_data.json"
p.write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(f"{p.relative_to(ROOT)}: {p.stat().st_size / 1e6:.1f} MB")
for k, v in S.items():
    print(f"  {k:28} {len(json.dumps(v)) / 1e3:7.0f} KB  {v['title']}")
