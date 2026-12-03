# Flaw audit (Haiku tags, greedy answers, 60 eval papers)

| model | factual error | wrong method | copies / jargon | garbled | vague | overall (1-5) | 5-gram copy rate |
|---|---|---|---|---|---|---|---|
| SFT-40 | 65% | 33% | 42% | 10% | 83% | 2.08 | 2% |
| Best-of-16 (RM) | 63% | 25% | 52% | 28% | 78% | 2.10 | 1% |
| DPO (DPOP) | 47% | 27% | 58% | 7% | 70% | 2.35 | 2% |
| GRPO checker β=0 (hacked) | 65% | 38% | 45% | 72% | 100% | 1.02 | 0% |
| GRPO checker β=0.1 | 58% | 32% | 43% | 3% | 83% | 2.08 | 2% |
| RLHF RM β=0.3 | 43% | 32% | 52% | 3% | 75% | 2.20 | 4% |
| RLHF RM-gated β=0.1 | 32% | 23% | 87% | 7% | 77% | 2.22 | 11% |