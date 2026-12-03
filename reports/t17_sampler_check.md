# Sampler mismatch: pure temp-1 vs the GRPO training sampler (4 samples x 60 eval papers)

| model | pass (pure temp 1) | word-salad (pure) | pass (top-k 20 / top-p 0.95) | word-salad (top-k) |
|---|---|---|---|---|
| SFT-40 | 73% | 1% | 78% | 0% |
| DPO (DPOP) | 80% | 0% | 82% | 0% |
| GRPO checker β=0 | 85% | 1% | 84% | 0% |
| GRPO checker β=0.1 | 79% | 1% | 81% | 0% |
| RLHF RM β=0.1 | 25% | 64% | 68% | 5% |
| RLHF RM-gated β=0.1 | 20% | 32% | 78% | 0% |
| RLHF RM β=0.3 | 28% | 42% | 82% | 0% |