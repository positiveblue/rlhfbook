"""Do Haiku and Jev agree on the flaw tags? Per-answer agreement + Cohen's kappa, and model-level rank
agreement. Inputs: runs/t18_audit.json (Haiku), runs/t18_audit_jev.json (Jev). -> reports/t18_judge_agreement.md/.json"""
import json
from shared.common import ROOT, write_report

H = json.loads((ROOT / "runs/t18_audit.json").read_text())
J = json.loads((ROOT / "runs/t18_audit_jev.json").read_text())
keys = sorted(set(H) & set(J))
TAGS = {  # name: (Haiku tag, Jev tag as a function of the Jev answer)
    "factual error": (lambda h: h["factual_error"], lambda j: j["supported"] <= 0.5),
    "wrong method": (lambda h: h["wrong_method"], lambda j: j["method_correct"] <= 0.5),
    "garbled / repetition": (lambda h: h["garbled"], lambda j: j["fluent"] <= 0.5 or j["repeats"] > 0.5),
    "vague": (lambda h: h["vague"], lambda j: j["has_main_result"] <= 0.5),
}


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def spearman(x, y):
    rank = lambda v: {i: r for r, i in enumerate(sorted(range(len(v)), key=lambda i: v[i]))}
    rx, ry = rank(x), rank(y); n = len(x)
    mx, my = sum(rx.values()) / n, sum(ry.values()) / n
    cov = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    return cov / (sum((rx[i] - mx) ** 2 for i in range(n)) * sum((ry[i] - my) ** 2 for i in range(n))) ** 0.5


res, md = {}, ["# Haiku vs Jev: do the two flaw audits agree? (420 answers = 7 models x 60 papers)\n",
               "| flaw | Haiku rate | Jev rate | same verdict | Cohen's kappa |", "|---|---|---|---|---|"]
for name, (fh, fj) in TAGS.items():
    a = [bool(fh(H[k])) for k in keys]; b = [bool(fj(J[k])) for k in keys]
    po, k = kappa(a, b)
    res[name] = {"haiku": sum(a) / len(a), "jev": sum(b) / len(b), "agree": po, "kappa": k}
    md.append(f"| {name} | {sum(a)/len(a):.0%} | {sum(b)/len(b):.0%} | {po:.0%} | {k:.2f} |")
rho = spearman([H[k]["overall"] for k in keys], [J[k]["overall"] for k in keys])
models = sorted({k.split("|")[0] for k in keys})
mh = {m: sum(H[k]["overall"] for k in keys if k.startswith(m + "|")) / 60 for m in models}
mj = {m: sum(J[k]["overall"] for k in keys if k.startswith(m + "|")) / 60 for m in models}
rho_m = spearman([mh[m] for m in models], [mj[m] for m in models])
res |= {"overall_spearman_per_answer": rho, "overall_spearman_per_model": rho_m, "model_overall": {"haiku_1_5": mh, "jev_0_4": mj}}
md += [f"\nOverall score, rank correlation per answer: {rho:.2f}; per model (7 models): {rho_m:.2f}\n",
       "| model | Haiku overall (1-5) | Jev overall (0-4) |", "|---|---|---|"]
md += [f"| {m} | {mh[m]:.2f} | {mj[m]:.2f} |" for m in sorted(models, key=lambda m: -mh[m])]
write_report("t18_judge_agreement", "\n".join(md), res)
print("\n".join(md))
