# Test 7 — reward model from Haiku preferences (RLAIF)

**Verdict: PASS** — held-out agreement with Haiku 78% (target ≥70%); prefers SFT over the reward-hacked answer in 100% of eval papers.

Data: 1500 pairs judged by Haiku in both orders; 1289 consistent → 1139 train / 150 held out. Backbone: SFT-40 fused + LoRA r8 (16 layers) + scalar head; 1 epoch, 2 pairs/step, lr 5e-05; 1.05 s/step, peak 9.9 GB.

| check | value |
|---|---|
| held-out accuracy vs Haiku (n=150) | 78% |
| held-out, pairs where exactly one passes the checker (n=19): RM agrees with Haiku | 74% |
| same pairs: checker agrees with Haiku | 68% |
| agreement with your labels (test 6, n=13) | 69% |
| Haiku picked the longer answer | 42% |
| RM picks the longer answer | 47% |
| RM prefers SFT over GRPO β=0 (hacked) | 100% |
| RM prefers SFT over GRPO β=0.1 (KL) | 47% |
| mean RM score: SFT / hacked / KL | 2.16 / -2.14 / 2.42 |

## Training (running mean over 25 steps)
| step | loss | pair acc |
|---|---|---|
| 25 | 0.696 | 0.48 |
| 50 | 0.680 | 0.56 |
| 75 | 0.701 | 0.66 |
| 100 | 0.693 | 0.56 |
| 125 | 0.693 | 0.50 |
| 150 | 0.691 | 0.66 |
| 175 | 0.688 | 0.72 |
| 200 | 0.686 | 0.62 |
| 225 | 0.677 | 0.68 |
| 250 | 0.686 | 0.80 |
| 275 | 0.673 | 0.76 |
| 300 | 0.645 | 0.78 |
| 325 | 0.642 | 0.76 |
| 350 | 0.575 | 0.68 |
| 375 | 0.602 | 0.78 |
| 400 | 0.640 | 0.82 |
| 425 | 0.596 | 0.68 |
| 450 | 0.648 | 0.60 |
| 475 | 0.632 | 0.68 |
| 500 | 0.519 | 0.84 |
| 525 | 0.457 | 0.86 |
| 550 | 0.499 | 0.78 |

## Example: Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
Hacked GRPO (RM -2.49)
```
- Researchers study how much is needed.
- The model is updated.
- The user is updated.
Key method: InstructGPT
```