# Forgetting: GSM8K accuracy after post-training on paper explanations (200 problems, greedy, max 1024 tokens)

| model | accuracy | mean length (tokens) | truncated |
|---|---|---|---|
| base | 64% | 516 | 27% |
| SFT-40 | 12% | 672 | 61% |
| Rejection sampling | 4% | 475 | 42% |
| DPO (DPOP) | 16% | 625 | 56% |
| RLHF RM-gated | 22% | 193 | 9% |

| comparison | difference | 95% interval |
|---|---|---|
| SFT-40 − base | -51.5% | [-58.5%, -44.0%] |
| Rejection sampling − base | -60.0% | [-66.5%, -53.0%] |
| Rejection sampling − SFT-40 | -8.5% | [-13.5%, -3.5%] |
| DPO (DPOP) − base | -48.0% | [-55.5%, -40.5%] |
| DPO (DPOP) − SFT-40 | +3.5% | [-1.0%, +8.0%] |
| RLHF RM-gated − base | -41.0% | [-48.5%, -33.5%] |
| RLHF RM-gated − SFT-40 | +10.5% | [+4.5%, +16.5%] |