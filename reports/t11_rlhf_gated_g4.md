# Test 11 — GRPO, reward=rm_gated, beta=0.1, group=4, adv=mean/std, loss=grpo (KL ref = SFT)

Train reward 1.96 → 2.89 over 400 iters; Haiku prefers it over SFT in 74% of eval papers.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 85% |
| checker pass (sampled) | 76% | 75% |
| checker pass (sampled top-k 20 / top-p 0.95, as in GRPO training) | — | 80% |
| method_ok (sampled) | 77% | 79% |
| mean words (greedy) | 45.0 | 45.8 |
| mean RM score (greedy) | 2.16 | 4.01 |
| KL from SFT (per token, own samples) | 0 | 0.619 |
| Haiku prefers this over SFT | — | 74% |
| RM prefers this over SFT | — | 97% |

## Training curve
| iter | RM reward | KL | avg tokens |
|---|---|---|---|
| 5 | 1.96 | 0.039 | 64.4 |
| 25 | 1.26 | 0.613 | 63.0 |
| 45 | 1.23 | 0.507 | 65.8 |
| 65 | 1.35 | 0.559 | 54.5 |
| 85 | 2.59 | 0.618 | 65.4 |
| 105 | 2.67 | 0.515 | 65.2 |
| 125 | 2.29 | 0.487 | 63.2 |
| 145 | 1.96 | 0.375 | 65.6 |
| 165 | 2.33 | 0.550 | 61.0 |
| 185 | 0.81 | 0.513 | 63.2 |
| 205 | 1.98 | 0.517 | 59.2 |
| 225 | 1.99 | 0.475 | 58.9 |
| 245 | 2.81 | 0.467 | 57.5 |
| 265 | 2.78 | 0.412 | 61.5 |
| 285 | 2.75 | 0.432 | 62.5 |
| 305 | 2.14 | 0.461 | 62.5 |
| 325 | 1.88 | 0.654 | 63.0 |
| 345 | 2.88 | 0.384 | 61.8 |
| 365 | 2.75 | 0.536 | 57.3 |
| 385 | 2.02 | 0.483 | 59.7 |
| 400 | 2.89 | 0.379 | 63.3 |

## Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
RLHF (RM 3.58, judge ('A', 'B'))
```
- Language models can be made to match human intent by fine-tuning.
- The paper collects outputs from human labelers, which are used to fine-tune GPT-3.
- It also finds that 1.3B-parameter models are preferred over 175B-parameter models.
Key method: InstructGPT
```

## Direct Preference Optimization: Your Language Model is Secretly a Reward Model
SFT (RM 1.73)
```
- Language models are often tuned to behave better, not to be tuned to behave better.
- Existing methods estimate a reward model from human labels, then fine-tune the model.
- This paper proposes a simpler approach: a direct reward model and a classification loss.
Key method: Direct Preference Optimization
```
RLHF (RM 3.70, judge ('A', 'A'))
```
- Large language models are often tuned to match human preferences, which is a common challenge.
- Existing methods need extra hyperparameters, which is unstable and inefficient.
- The new method, DPO, extracts the optimal policy in closed form, eliminating sampling.
Key method: Direct Preference Optimization
```

## DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
SFT (RM -1.25)
```
- DeepSeekMath is a model that scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
Key method: GRPO
```
RLHF (RM 4.27, judge ('A', 'A'))
```
- DeepSeekMath 7B continues pre-training on 120B math tokens.
- It scores 51.7% on the competition-level MATH benchmark without external toolkits.
- GRPO is a variant of PPO that improves reasoning while reducing memory usage.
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
RLHF (RM 4.92, judge ('B', 'A'))
```
- The paper alternates between sampling data and optimizing a surrogate objective.
- It proposes a new family of methods, called proximal policy optimization, which can run multiple epochs.
- It is simpler to implement, more general, and has better sample complexity.
Key method: proximal policy optimization
```