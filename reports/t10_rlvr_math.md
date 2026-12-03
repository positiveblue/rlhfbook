# Test 10 — RLVR on GSM8K: do length and accuracy both rise?

**Verdict: FAIL as specified (length fell, accuracy flat) → use a published figure for the classic curve, or redesign (see below).**

Setup: Qwen3.5-0.8B-Base + LoRA (16 layers, r=8), mlx-lm-lora GRPO, 100 steps × 1 problem × 4 samples,
max 768 completion tokens, lr 3e-6, β=0.04, temp 1.0. Reward = 1 if final `#### n` equals gold, else 0.
Eval: greedy, 100 GSM8K test problems, 512-token cap.

| checkpoint | accuracy | mean length (tokens) | truncated at 512 |
|---|---|---|---|
| base (step 0) | 59% | 349 | 45% |
| step 50 | 54% | 363 | 43% |
| step 100 | 54% | 299 | 26% |

Notes
- Accuracy change is within noise (±~5 pts at n=100).
- Length and truncation drop: the base model is already verbose (saw reasoning data in pretraining);
  cut-off answers score 0, so the cheapest win is finishing within budget → shorter.
- Training reward (20 samples per 5-step window) noisy around 0.55, no trend; KL to reference plateaus ~0.02.
- Step time ~21–27 s (4 × 768 tokens) → ~1,000 steps/night.

Options for section 6
1. Show the published R1 / DAPO length+accuracy curve (cited), and our run as "the reward shapes behaviour:
   here it taught brevity" — honest and on-message.
2. Redesign for the classic shape: harder problems (MATH) + longer budget (1024+) + more steps/samples overnight.

## Re-check after the stop-token fix (2026-11-28)
The upstream Qwen3.5 base config only stops at `<|endoftext|>`, not `<|im_end|>`. Re-evaluated with the fixed
local model (`models/qwen35-08b-base`): base 59% / 349 tok / 43% truncated; step 50 52% / 362 / 44%;
step 100 55% / 300 / 28%. Same conclusion: the long math answers were genuinely long, not run-on.
(GRPO training samples could still run past `<|im_end|>`; any future math run uses the fixed model.)
