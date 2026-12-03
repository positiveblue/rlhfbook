# Forgetting: GSM8K accuracy after post-training on paper explanations (200 problems, greedy)

| model | accuracy | mean length (tokens) | truncated |
|---|---|---|---|
| base | 59% | 341 | 42% |
| SFT-40 | 12% | 360 | 61% |
| Rejection sampling | 3% | 263 | 42% |
| DPO (DPOP) | 16% | 339 | 56% |
| RLHF RM-gated | 22% | 147 | 9% |

| comparison | difference | 95% interval |
|---|---|---|
| SFT-40 − base | -47.0% | [-54.0%, -39.5%] |
| Rejection sampling − base | -56.0% | [-63.0%, -49.0%] |
| Rejection sampling − SFT-40 | -9.0% | [-14.5%, -4.0%] |
| DPO (DPOP) − base | -43.5% | [-50.5%, -36.0%] |
| DPO (DPOP) − SFT-40 | +3.5% | [-1.0%, +8.0%] |
| RLHF RM-gated − base | -37.0% | [-44.0%, -29.5%] |
| RLHF RM-gated − SFT-40 | +10.0% | [+3.5%, +16.0%] |