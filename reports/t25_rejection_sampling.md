# Test 25 — rejection sampling (best of 8 by RM-gated reward, 400 prompts, then 1 epoch SFT from SFT-40)

Picks: mean reward 2.24 vs 0.39 for all samples; rules pass 80% vs 67%.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 80% |
| checker pass (sampled) | 76% | 67% |
| checker pass (sampled top-k 20 / top-p 0.95, as in GRPO training) | — | 71% |
| method_ok (sampled) | 77% | 67% |
| mean words (greedy) | 45.0 | 44.6 |
| mean RM score (greedy) | 2.16 | 2.61 |
| KL from SFT (per token, own samples) | 0 | 0.697 |
| Haiku prefers this over SFT | — | 49% |
| RM prefers this over SFT | — | 65% |