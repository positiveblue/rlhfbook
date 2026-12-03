"""Book concepts, shown with data we already have (CPU only, no API calls).

1. rollout      one real RLHF rollout as the RL example (state x, action y = tokens, one reward) — replaces the thermostat
2. pg_family    our ablations as the book's policy-gradient family: REINFORCE (Ψ = r) → mean baseline (RLOO-style) → GRPO
3. clip         PPO clip statistics from every GRPO log (one update per batch → ratio = 1 → clip never fires)
4. gao          over-optimisation in the book's / Gao et al.'s axes: RM score and Haiku preference vs sqrt(KL), per checkpoint
5. kl_budget    every run: Haiku preference vs KL from SFT (the book's "KL budget"); online RL vs offline DPO
6. dpo_as_rm    "your LM is secretly a reward model": implicit reward β·log(π/π_SFT) accuracy on train / held-out pairs vs the explicit RM
7. bt_fit       Bradley–Terry calibration of the RM on 150 held-out pairs: predicted σ(gap) vs how often it matches Haiku
-> reports/t29_book_evidence.md / .json
"""

import json
import math
import re

from shared.common import BASE_MODEL, ROOT, write_report

R = lambda f: json.loads((ROOT / f"reports/{f}.json").read_text())
T = json.loads((ROOT / "talk_data.json").read_text())["sections"]
BOOT = R("t22_bootstrap")["models"]
out, md = {}, ["# Book concepts, with our data\n"]

# 1. one rollout
ex = T["8_rlhf_grpo"]["headline"]["grpo_example_step"]
paper = T["8_rlhf_grpo"]["headline"]["grpo_example_paper"]
best = max(ex, key=lambda e: e["reward"])
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
out["rollout"] = {"title": paper["title"], "abstract": paper["abstract"], "answer": best["text"], "reward": best["reward"],
                  "advantage": best["advantage"], "answer_tokens": len(tok.encode(best["text"].strip(), add_special_tokens=False)),
                  "vocab": len(tok), "step": paper["step"]}
md.append(f"## 1. One rollout\nstate = prompt ({paper['title']}), action = {out['rollout']['answer_tokens']} tokens from a vocabulary of "
          f"{out['rollout']['vocab']:,}, reward {best['reward']:.2f} (once, at the end)")

# 2. policy-gradient family
abl = {r["model"]: r for r in T["8_rlhf_grpo"]["headline"]["ablations"]}
w = R("t21_update_weights")["grpo"]
fam = [("REINFORCE", "Ψ = r", "gated, no baseline", "t11_rlhf_gated_nobaseline"),
       ("RLOO-style (mean baseline)", "Ψ = r − mean(group)", "gated, no std scaling", "t11_rlhf_gated_nostd"),
       ("GRPO", "Ψ = (r − mean) / std", "RLHF RM-gated β=0.1", "t11_rlhf_gated")]
out["pg_family"] = [{"algorithm": a, "psi": psi, "run": m, "haiku": abl[m]["haiku_vs_sft"], "ci": abl[m]["haiku_ci"],
                     "frac_negative": w[run]["frac_negative"], "mean_abs_weight": w[run]["mean_abs"], "max_abs_weight": w[run]["max_abs"],
                     "words": abl[m]["words"], "kl": abl[m]["kl"]} for a, psi, m, run in fam]
out["pg_family_group4"] = {"haiku": abl["gated, group of 4"]["haiku_vs_sft"], "ci": abl["gated, group of 4"]["haiku_ci"]}
md += ["\n## 2. Policy-gradient family", "| algorithm | Ψ | Haiku vs SFT | negative weights | mean |w| |", "|---|---|---|---|---|"]
md += [f"| {r['algorithm']} | {r['psi']} | {r['haiku']:.0%} | {r['frac_negative']:.0%} | {r['mean_abs_weight']:.2f} |" for r in out["pg_family"]]
md.append("Note: our 'RLOO-style' run subtracts the group mean including the sample itself; RLOO leaves it out "
          "(same thing scaled by G/(G−1)).")

# 3. clip statistics
clip = {}
for log in sorted(ROOT.glob("runs/t*/log.txt")):
    tot = [float(x) for x in re.findall(r"Clipping:.*?total=([\d.]+)", log.read_text())]
    if len(tot) > 5:
        clip[log.parent.name] = {"reports": len(tot), "max_total": max(tot)}
out["clip"] = clip
md.append(f"\n## 3. PPO clipping\n{len(clip)} GRPO runs, {sum(c['reports'] for c in clip.values())} logged steps, "
          f"max clipped fraction {max(c['max_total'] for c in clip.values()):.3f}. With one update per batch π_old = π, "
          "so the ratio is 1 and the loss gradient is exactly A·∇log π.")

# 4. Gao-style curves
t16 = R("t16_overopt")
names = {"t11_rlhf": "RM only", "t11_rlhf_gated": "RM + rules guardrail", "t08_grpo_b0": "rule checker only, β=0"}
out["gao"] = {names[run]: [{"step": s, "sqrt_kl": math.sqrt(max(v["kl_from_sft"], 0)), "kl": v["kl_from_sft"], "rm": v["rm_mean"],
                            "haiku": v["judge_win_vs_sft"]} for s, v in pts.items() if s != "final"] for run, pts in t16.items()}
md.append("\n## 4. Over-optimisation vs √KL\n" + "\n".join(
    f"- {n}: " + ", ".join(f"√KL {p['sqrt_kl']:.2f} → RM {p['rm']:.1f} / Haiku {p['haiku']:.0%}" for p in pts) for n, pts in out["gao"].items()))

# 5. KL budget
runs = [("SFT-40", "start", None, 0.0, 0.5, None),
        ("DPO (DPOP)", "offline: preference pairs", "DPO (DPOP)", T["7_dpo"]["headline"]["dpop"]["kl"], None, None)]
for r in T["8_rlhf_grpo"]["headline"]["main_runs"] + T["8_rlhf_grpo"]["headline"]["ablations"][1:]:
    runs.append((r["model"], "online RL: reward model", r["model"], r["kl"], None, None))
for r in T["6_reward_hacking_checker"]["headline"]["beta_sweep"]:
    kl = r.get("kl")
    if kl is None and r["beta"] == "β=0":
        kl = t16["t08_grpo_b0"]["final"]["kl_from_sft"]
    if kl is not None:
        runs.append((r["model"], "online RL: rule checker", r["model"], kl, r["haiku_vs_sft"], None))
pts = []
for name, kind, bkey, kl, win, _ in runs:
    b = BOOT.get(bkey, {}).get("haiku_win") if bkey else None
    pts.append({"run": name, "kind": kind, "kl": kl, "haiku": win if win is not None else (b["mean"] if b else None),
                "lo": b["lo"] if b else None, "hi": b["hi"] if b else None})
out["kl_budget"] = [p for p in pts if p["haiku"] is not None]
md += ["\n## 5. KL budget", "| run | kind | KL from SFT | Haiku vs SFT |", "|---|---|---|---|"]
md += [f"| {p['run']} | {p['kind']} | {p['kl']:.2f} | {p['haiku']:.0%} |" for p in sorted(out["kl_budget"], key=lambda p: p["kl"])]
md.append("Missing: GRPO checker β=0.1 (KL not measured for that run).")

# 6. DPO as a reward model
d = R("t21_update_weights")["dpo"]
acc = {s: sum(m > 0 for m in d[s]["margins"]) / len(d[s]["margins"]) for s in ("train", "val")}
out["dpo_as_rm"] = {"implicit_train": acc["train"], "implicit_heldout": acc["val"], "explicit_rm_heldout": R("t07_reward_model")["val_acc"]}
md.append(f"\n## 6. DPO's implicit reward as a reward model\nranks the chosen answer higher: train pairs {acc['train']:.0%}, "
          f"held-out pairs {acc['val']:.0%}; our explicit RM on held-out pairs {out['dpo_as_rm']['explicit_rm_heldout']:.0%}")

# 7. Bradley-Terry fit
vs = R("t07_reward_model")["val_scores"]
gaps = [v["chosen"] - v["rejected"] for v in vs]
bins = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 99)]
fit = []
for lo, hi in bins:
    g = [x for x in gaps if lo <= abs(x) < hi]
    if g:
        fit.append({"abs_gap": f"{lo}–{hi if hi < 99 else '+'}", "n": len(g), "predicted": sum(1 / (1 + math.exp(-abs(x))) for x in g) / len(g),
                    "observed": sum(x > 0 for x in g) / len(g)})
out["bt_fit"] = {"bins": fit, "accuracy": sum(x > 0 for x in gaps) / len(gaps), "n": len(gaps)}
md += ["\n## 7. Bradley–Terry fit (RM on 150 held-out Haiku-labelled pairs)", "| |r_A − r_B| | pairs | BT predicts agreement | observed |",
       "|---|---|---|---|"]
md += [f"| {b['abs_gap']} | {b['n']} | {b['predicted']:.0%} | {b['observed']:.0%} |" for b in fit]
write_report("t29_book_evidence", "\n".join(md), out)
print("\n".join(md))
