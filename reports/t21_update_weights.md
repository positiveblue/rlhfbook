# How much each method weights each sample

## Best-of-16 (InstructGPT paper): weight 1 on the RM's pick, 0 elsewhere
| sample | RM | weight |
|---|---|---|
| 4 | 3.07 | 1 |
| 15 | 2.39 | 0 |
| 10 | 2.38 | 0 |
| 12 | 1.57 | 0 |
| 3 | 1.53 | 0 |
| 11 | 1.40 | 0 |
| 6 | 1.21 | 0 |
| 2 | 0.79 | 0 |
| 13 | 0.59 | 0 |
| 14 | 0.56 | 0 |
| 8 | 0.20 | 0 |
| 9 | -0.44 | 0 |
| 0 | -1.01 | 0 |
| 5 | -1.14 | 0 |
| 1 | -2.11 | 0 |
| 7 | -3.40 | 0 |

## GRPO advantages (gated RLHF), example step 244: weights can be negative
| rollout | RM-gated reward | advantage (weight) | start of answer |
|---|---|---|---|
| 3 | 4.85 | +0.89 | - The paper revisits the exploration-exploitation trade-off. Past fixe |
| 0 | 4.79 | +0.88 | - LLM exploration is a common challenge. Existing fixes are sample-cen |
| 6 | 4.19 | +0.77 | - LLM exploration is a common challenge, but current fixes usually see |
| 2 | 4.13 | +0.76 | - The paper fixes existing fixes rooted in uncertain, single-trajector |
| 5 | 2.88 | +0.54 | - This paper focuses on how to avoid misleading heuristics tied to one |
| 1 | -7.18 | -1.27 | - The paper introduces a theoretical explanation of reward sampling, f |
| 7 | -7.23 | -1.28 | - This paper focuses on building a theoretical link between reward sig |
| 4 | -7.30 | -1.30 | - The paper fixes the paper in a distributed version of learning. It i |

| run | share of negative weights | mean abs weight | max abs weight |
|---|---|---|---|
| t11_rlhf_gated | 40% | 0.81 | 2.64 |
| t11_rlhf_gated_nostd | 43% | 0.83 | 8.92 |
| t11_rlhf_gated_nobaseline | 15% | 2.34 | 6.97 |

## DPO implicit per-pair weight σ(r̂_rejected − r̂_chosen), r̂ = β·log(π/π_SFT), β = 0.1
| pairs | mean weight | share with weight > 0.5 (model still prefers rejected) | margin r̂_c − r̂_r | log-prob gap chosen − rejected: SFT → DPO (per token) |
|---|---|---|---|---|
| train (150) | 0.283 | 16% | +1.141 | 0.214 → 0.401 |
| val (150) | 0.431 | 33% | +0.303 | 0.177 → 0.224 |

At the start of DPO (π = π_SFT) every pair has weight σ(0) = 0.5; the weight falls as the model learns the pair.