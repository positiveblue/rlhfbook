# Haiku vs Jev: do the two flaw audits agree? (420 answers = 7 models x 60 papers)

| flaw | Haiku rate | Jev rate | same verdict | Cohen's kappa |
|---|---|---|---|---|
| factual error | 53% | 50% | 79% | 0.57 |
| wrong method | 30% | 15% | 79% | 0.41 |
| garbled / repetition | 19% | 20% | 84% | 0.50 |
| vague | 81% | 19% | 38% | 0.10 |

Overall score, rank correlation per answer: 0.57; per model (7 models): 0.79

| model | Haiku overall (1-5) | Jev overall (0-4) |
|---|---|---|
| DPO (DPOP) | 2.35 | 2.67 |
| RLHF RM-gated β=0.1 | 2.22 | 2.73 |
| RLHF RM β=0.3 | 2.20 | 2.72 |
| Best-of-16 (RM) | 2.10 | 2.49 |
| GRPO checker β=0.1 | 2.08 | 2.52 |
| SFT-40 | 2.08 | 2.36 |
| GRPO checker β=0 (hacked) | 1.02 | 1.10 |