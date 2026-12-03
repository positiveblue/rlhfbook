# Bootstrap 95% intervals (60 eval papers, 10,000 resamples of papers)

| model | Haiku prefers over SFT | checker pass (greedy) | mean RM score | factual error (Haiku) | factual error (Jev) |
|---|---|---|---|---|---|
| SFT-40 | — | 88% [80%, 95%] | 2.16 [1.78, 2.53] | 65% [53%, 77%] | 62% [48%, 73%] |
| Best-of-16 (RM) | 58% [46%, 71%] approx | — | — | 63% [50%, 75%] | 57% [43%, 68%] |
| DPO (DPOP) | 70% [59%, 80%] | 85% [75%, 93%] | 3.07 [2.76, 3.36] | 47% [35%, 58%] | 37% [25%, 48%] |
| GRPO checker β=0 (hacked) | 2% [0%, 7%] | 87% [77%, 95%] | — | 65% [53%, 77%] | 95% [88%, 100%] |
| GRPO checker β=0.01 | 0% [0%, 0%] | 87% [78%, 95%] | -3.51 [-3.63, -3.35] | — | — |
| GRPO checker β=0.03 | 56% [44%, 68%] | 87% [77%, 95%] | 2.39 [2.07, 2.69] | — | — |
| GRPO checker β=0.1 | 61% [49%, 72%] | 80% [68%, 90%] | — | 58% [45%, 70%] | 58% [45%, 70%] |
| GRPO checker β=0.3 | 49% [38%, 61%] | 88% [80%, 95%] | 2.16 [1.79, 2.52] | — | — |
| RLHF RM β=0.1 (ungated) | 82% [73%, 91%] | 83% [73%, 92%] | 4.02 [3.84, 4.18] | — | — |
| RLHF RM β=0.3 | 62% [50%, 73%] | 87% [77%, 95%] | 3.17 [2.88, 3.43] | 43% [32%, 57%] | 23% [13%, 35%] |
| RLHF RM-gated β=0.1 | 84% [75%, 92%] | 85% [75%, 93%] | 4.01 [3.83, 4.16] | 32% [20%, 43%] | 18% [10%, 28%] |
| gated, group of 4 | 74% [64%, 83%] | 85% [75%, 93%] | 4.01 [3.87, 4.15] | — | — |
| gated, no std scaling | 76% [65%, 86%] | 82% [72%, 92%] | 4.04 [3.86, 4.21] | — | — |
| gated, no KL (β=0) | 63% [52%, 74%] | 82% [72%, 92%] | 4.23 [3.90, 4.48] | — | — |
| gated, no baseline | 15% [8%, 22%] | 80% [70%, 90%] | 2.17 [1.94, 2.40] | — | — |

## Paired differences (same papers)
If the interval excludes 0 the difference is solid; 'sign flips' = share of resamples where the difference has the other sign.

| comparison | difference | 95% interval | sign flips |
|---|---|---|---|
| RLHF RM-gated β=0.1 − DPO (DPOP) [haiku_win] | +14% | [+2%, +27%] | 1.8% |
| RLHF RM-gated β=0.1 − GRPO checker β=0.1 [haiku_win] | +23% | [+12%, +35%] | 0.0% |
| RLHF RM-gated β=0.1 − RLHF RM β=0.1 (ungated) [haiku_win] | +2% | [-9%, +13%] | 40.6% |
| RLHF RM-gated β=0.1 − gated, group of 4 [haiku_win] | +10% | [-1%, +21%] | 4.8% |
| RLHF RM-gated β=0.1 − gated, no std scaling [haiku_win] | +8% | [-1%, +18%] | 4.7% |
| RLHF RM-gated β=0.1 − gated, no KL (β=0) [haiku_win] | +21% | [+9%, +32%] | 0.0% |
| RLHF RM-gated β=0.1 − gated, no baseline [haiku_win] | +69% | [+58%, +79%] | 0.0% |
| GRPO checker β=0.1 − GRPO checker β=0 (hacked) [haiku_win] | +58% | [+47%, +70%] | 0.0% |
| RLHF RM-gated β=0.1 − SFT-40 [pass] | -3% | [-10%, +3%] | 22.2% |
| DPO (DPOP) − SFT-40 [factual_error_haiku] | -18% | [-35%, -2%] | 1.8% |
| RLHF RM-gated β=0.1 − SFT-40 [factual_error_haiku] | -33% | [-50%, -17%] | 0.0% |
| RLHF RM-gated β=0.1 − DPO (DPOP) [factual_error_haiku] | -15% | [-30%, +0%] | 4.0% |
| DPO (DPOP) − SFT-40 [factual_error_jev] | -25% | [-40%, -10%] | 0.0% |
| RLHF RM-gated β=0.1 − SFT-40 [factual_error_jev] | -43% | [-57%, -28%] | 0.0% |
| RLHF RM-gated β=0.1 − DPO (DPOP) [factual_error_jev] | -18% | [-33%, -3%] | 1.0% |
| DPO (DPOP) − SFT-40 [haiku_win] | +20% | [+9%, +30%] | 0.0% |
| GRPO checker β=0 (hacked) − SFT-40 [haiku_win] | -48% | [-50%, -43%] | 0.0% |
| GRPO checker β=0.01 − SFT-40 [haiku_win] | -50% | [-50%, -50%] | 0.0% |
| GRPO checker β=0.03 − SFT-40 [haiku_win] | +6% | [-6%, +18%] | 18.3% |
| GRPO checker β=0.1 − SFT-40 [haiku_win] | +11% | [-1%, +22%] | 4.0% |
| GRPO checker β=0.3 − SFT-40 [haiku_win] | -1% | [-12%, +11%] | 47.4% |
| RLHF RM β=0.1 (ungated) − SFT-40 [haiku_win] | +32% | [+23%, +41%] | 0.0% |
| RLHF RM β=0.3 − SFT-40 [haiku_win] | +12% | [+0%, +23%] | 3.0% |
| RLHF RM-gated β=0.1 − SFT-40 [haiku_win] | +34% | [+25%, +42%] | 0.0% |
| gated, group of 4 − SFT-40 [haiku_win] | +24% | [+14%, +33%] | 0.0% |
| gated, no std scaling − SFT-40 [haiku_win] | +26% | [+15%, +36%] | 0.0% |
| gated, no KL (β=0) − SFT-40 [haiku_win] | +13% | [+2%, +24%] | 1.5% |
| gated, no baseline − SFT-40 [haiku_win] | -35% | [-42%, -28%] | 0.0% |