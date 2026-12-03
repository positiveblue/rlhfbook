# Flaw audit with Jev (jev-1.14.0; flaw = p > 0.5; greedy answers, 60 eval papers)

| model | factual error | wrong method | jargon | garbled | repetition | vague | overall (0-4) | 5-gram copy rate |
|---|---|---|---|---|---|---|---|---|
| SFT-40 | 62% | 17% | 97% | 15% | 5% | 10% | 2.36 | 2% |
| Best-of-16 (RM) | 57% | 18% | 100% | 25% | 7% | 5% | 2.49 | 1% |
| DPO (DPOP) | 37% | 15% | 100% | 8% | 7% | 5% | 2.67 | 2% |
| GRPO checker β=0 (hacked) | 95% | 18% | 98% | 50% | 18% | 100% | 1.10 | 0% |
| GRPO checker β=0.1 | 58% | 15% | 97% | 5% | 0% | 3% | 2.52 | 2% |
| RLHF RM β=0.3 | 23% | 8% | 100% | 8% | 3% | 5% | 2.72 | 4% |
| RLHF RM-gated β=0.1 | 18% | 15% | 100% | 8% | 2% | 3% | 2.73 | 11% |
| Base (chat template) | 5% | 40% | 100% | 17% | 5% | 5% | 2.96 | 18% |
| Rejection sampling | 55% | 25% | 100% | 22% | 3% | 8% | 2.34 | 2% |

Input tokens billed: 618,429