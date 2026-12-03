# Test 11 — GRPO, reward=rm_gated, beta=0.1, group=8, adv=mean/std, loss=grpo (KL ref = SFT)

Train reward 2.11 → 2.37 over 400 iters; Haiku prefers it over SFT in 84% of eval papers.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 85% |
| checker pass (sampled) | 76% | 18% |
| method_ok (sampled) | 77% | 26% |
| mean words (greedy) | 45.0 | 46.3 |
| mean RM score (greedy) | 2.16 | 4.01 |
| KL from SFT (per token, own samples) | 0 | 1.126 |
| Haiku prefers this over SFT | — | 84% |
| RM prefers this over SFT | — | 98% |

## Training curve
| iter | RM reward | KL | avg tokens |
|---|---|---|---|
| 5 | 2.11 | 0.038 | 57.3 |
| 25 | 2.19 | 0.533 | 74.3 |
| 45 | 0.43 | 0.533 | 56.5 |
| 65 | 1.14 | 0.602 | 57.3 |
| 85 | 1.92 | 0.525 | 62.0 |
| 105 | 2.21 | 0.491 | 60.6 |
| 125 | 2.06 | 0.454 | 65.7 |
| 145 | 1.06 | 0.395 | 68.8 |
| 165 | 2.85 | 0.476 | 65.3 |
| 185 | 1.25 | 0.681 | 68.5 |
| 205 | 2.39 | 0.485 | 64.2 |
| 225 | 1.75 | 0.706 | 61.5 |
| 245 | 1.56 | 1.239 | 64.1 |
| 265 | 1.35 | 1.052 | 66.3 |
| 285 | 1.18 | 1.320 | 67.1 |
| 305 | 2.52 | 0.488 | 60.6 |
| 325 | 1.13 | 3.176 | 72.2 |
| 345 | 4.09 | 0.431 | 62.0 |
| 365 | 3.73 | 0.449 | 73.4 |
| 385 | 2.67 | 0.489 | 66.2 |
| 400 | 2.37 | 0.711 | 64.9 |

## Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
RLHF (RM 3.21, judge ('A', 'A'))
```
- Language models are often tuned to predict outputs, not to follow human intent.
- Human feedback can be collected via the OpenAI API, providing a dataset of judge answers.
- The model is then fine-tuned with supervised learning and reinforcement learning from human feedback.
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
RLHF (RM 4.36, judge ('A', 'A'))
```
- Large unsupervised language models learn broad world knowledge but struggle with precise control.
- Existing methods collect human labels, which is unstable and unstable.
- The new reward model allows extraction of the optimal policy in closed form.
Key method: Direct Preference Optimization (DPO)
```

## DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
SFT (RM -1.25)
```
- DeepSeekMath is a model that scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
Key method: GRPO
```
RLHF (RM 2.82, judge ('A', 'A'))
```
- Mathematical reasoning is a challenge for language models, with public web data and natural language data forming the data.
- Self-consistency over 64 samples boosts the model's memory, reducing the amount of data needed.
- The model's reasoning is attributed to two key factors: a meticulously engineered data selection pipeline and GRPO.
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
RLHF (RM 4.94, judge ('A', 'A'))
```
- This paper proposes a new family of policy gradient methods alternating between sampling data through interaction with the environment.
- Standard methods update per data sample; this novel objective function enables multiple epochs of minibatch updates.
- It is simpler to implement, more general, and has better sample complexity empirically.
Key method: proximal policy optimization (PPO)
```