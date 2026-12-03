# Test 2 — M3 throughput (Qwen/Qwen3.5-0.8B-Base, bf16)

**Verdict: PASS** — target: ≥300 GRPO steps of ≥4 prompts × 8 samples overnight (8h).

Mean prompt length: 333 tokens; completions capped at 128 tokens.

## Generation
| batch | wall s | gen tokens | tokens/s | peak GB |
|---|---|---|---|---|
| 1 | 0.9 | 128 | 136 | 2.2 |
| 8 | 1.5 | 621 | 404 | 3.2 |
| 32 | 4.6 | 3064 | 661 | 3.9 |
| 64 | 10.1 | 6180 | 609 | 4.6 |

## Estimated GRPO step (generation + 1.3× micro-batched LoRA fwd/bwd, micro-batch 4)
| prompts×samples | gen s | fwd+bwd s | step s | steps / 8h | peak GB |
|---|---|---|---|---|---|
| 2×8=16 | 2.5 | 5.2 | 9.4 | 3077 | 8.8 |
| 4×8=32 | 4.6 | 10.5 | 18.3 | 1575 | 8.8 |
| 8×8=64 | 10.1 | 21.0 | 37.4 | 769 | 8.8 |

Estimate only; test 3 measures real library step times.
