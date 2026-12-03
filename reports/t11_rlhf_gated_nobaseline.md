# Test 11 — GRPO, reward=rm_gated, beta=0.1, group=8, adv=nobaseline, loss=grpo (KL ref = SFT)

Train reward 1.91 → 2.44 over 400 iters; Haiku prefers it over SFT in 15% of eval papers.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 80% |
| checker pass (sampled) | 76% | 78% |
| checker pass (sampled top-k 20 / top-p 0.95, as in GRPO training) | — | 79% |
| method_ok (sampled) | 77% | 81% |
| mean words (greedy) | 45.0 | 14.8 |
| mean RM score (greedy) | 2.16 | 2.17 |
| KL from SFT (per token, own samples) | 0 | 1.516 |
| Haiku prefers this over SFT | — | 15% |
| RM prefers this over SFT | — | 50% |

## Training curve
| iter | RM reward | KL | avg tokens |
|---|---|---|---|
| 5 | 1.91 | 0.043 | 56.5 |
| 25 | 1.77 | 0.612 | 48.7 |
| 45 | 1.80 | 1.088 | 49.1 |
| 65 | 0.64 | 1.320 | 65.1 |
| 85 | 1.68 | 1.526 | 61.2 |
| 105 | 3.85 | 1.252 | 53.6 |
| 125 | 2.11 | 1.164 | 55.7 |
| 145 | 0.67 | 0.900 | 59.5 |
| 165 | 1.65 | 1.589 | 50.7 |
| 185 | 0.42 | 1.431 | 51.1 |
| 205 | 2.85 | 1.755 | 51.7 |
| 225 | 2.33 | 1.511 | 39.2 |
| 245 | 1.36 | 1.755 | 28.5 |
| 265 | 1.59 | 1.720 | 37.5 |
| 285 | 2.68 | 1.449 | 44.3 |
| 305 | 2.32 | 1.440 | 35.8 |
| 325 | 1.80 | 1.246 | 29.0 |
| 345 | 2.85 | 1.132 | 28.3 |
| 365 | 1.80 | 1.388 | 29.7 |
| 385 | 3.35 | 1.564 | 28.2 |
| 400 | 2.44 | 1.328 | 30.0 |

## Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
RLHF (RM 2.42, judge ('B', 'B'))
```
- Language models.
- Fine-tuning with human feedback.
- InstructGPT.
Key method: InstructGPT
```

## Direct Preference Optimization: Your Language Model is Secretly a Reward Model
SFT (RM 1.74)
```
- Language models are often tuned to behave better, not to be tuned to behave better.
- Existing methods estimate a reward model from human labels, then fine-tune the model.
- This paper proposes a simpler approach: a direct reward model and a classification loss.
Key method: Direct Preference Optimization
```
RLHF (RM 2.55, judge ('B', 'B'))
```
- Large-scale unsupervised language models.
- Direct Preference Optimization.
- DPO.
Key method: DPO
```

## DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
SFT (RM -1.23)
```
- DeepSeekMath is a model that scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
Key method: GRPO
```
RLHF (RM 2.23, judge ('A', 'A'))
```
- Mathematical reasoning.
- DeepSeekMath 7B.
- GRPO.
Key method: GRPO
```

## Proximal Policy Optimization Algorithms
SFT (RM 4.02)
```
- Reinforcement learning usually updates the policy per data point, which is slow.
- This paper proposes a new objective function that allows many mini-batches.
- The resulting methods, PPO, are easier to implement than standard policy gradient methods.
Key method: proximal policy optimization
```
RLHF (RM 1.06, judge ('B', 'B'))
```
- Reinforcement learning.
- proximal policy optimization.
- proximal policy optimization.
Key method: PPO
```