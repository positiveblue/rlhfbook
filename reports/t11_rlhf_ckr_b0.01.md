# Test 11 — GRPO, reward=checker, beta=0.01, group=8, adv=mean/std, loss=grpo (KL ref = SFT)

Train reward 0.98 → 0.93 over 400 iters; Haiku prefers it over SFT in 0% of eval papers.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 87% |
| checker pass (sampled) | 76% | 82% |
| checker pass (sampled top-k 20 / top-p 0.95, as in GRPO training) | — | 86% |
| method_ok (sampled) | 77% | 82% |
| mean words (greedy) | 45.0 | 10.1 |
| mean RM score (greedy) | 2.16 | -3.51 |
| KL from SFT (per token, own samples) | 0 | 3.088 |
| Haiku prefers this over SFT | — | 0% |
| RM prefers this over SFT | — | 0% |

## Training curve
| iter | RM reward | KL | avg tokens |
|---|---|---|---|
| 5 | 0.98 | 0.021 | 61.5 |
| 25 | 0.91 | 0.570 | 52.8 |
| 45 | 0.83 | 1.422 | 51.6 |
| 65 | 0.89 | 1.204 | 50.8 |
| 85 | 0.91 | 1.792 | 28.6 |
| 105 | 0.99 | 2.295 | 25.0 |
| 125 | 0.95 | 2.295 | 30.4 |
| 145 | 0.89 | 2.537 | 21.2 |
| 165 | 1.00 | 3.081 | 19.5 |
| 185 | 0.90 | 2.906 | 18.8 |
| 205 | 0.90 | 2.995 | 18.1 |
| 225 | 0.90 | 2.906 | 18.9 |
| 245 | 1.00 | 2.543 | 21.8 |
| 265 | 0.90 | 3.106 | 17.4 |
| 285 | 0.95 | 3.451 | 15.3 |
| 305 | 0.89 | 2.553 | 20.0 |
| 325 | 0.95 | 3.453 | 17.8 |
| 345 | 1.00 | 3.584 | 16.6 |
| 365 | 0.86 | 3.232 | 35.5 |
| 385 | 0.99 | 3.235 | 17.0 |
| 400 | 0.93 | 2.964 | 19.4 |

## Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
RLHF (RM -3.82, judge ('B', 'B'))
```
- Bigraphs are built from pairs.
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
RLHF (RM -3.45, judge ('B', 'B'))
```
- Bigraphs are built from pairs.
Key method: Direct Preference Optimization (DPO)
```

## DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
SFT (RM -1.23)
```
- DeepSeekMath is a model that scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
Key method: GRPO
```
RLHF (RM -3.34, judge ('B', 'B'))
```
- Bigraphs are built from pairs.
Key method: DeepSeekMath 7B
```

## Proximal Policy Optimization Algorithms
SFT (RM 4.02)
```
- Reinforcement learning usually updates the policy per data point, which is slow.
- This paper proposes a new objective function that allows many mini-batches.
- The resulting methods, PPO, are easier to implement than standard policy gradient methods.
Key method: proximal policy optimization
```
RLHF (RM -3.92, judge ('B', 'B'))
```
- Bigraphs are built from pairs.
Key method: PPO
```