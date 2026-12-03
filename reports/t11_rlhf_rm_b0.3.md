# Test 11 — GRPO, reward=rm, beta=0.3, group=8, adv=mean/std, loss=grpo (KL ref = SFT)

Train reward 1.96 → 3.00 over 400 iters; Haiku prefers it over SFT in 62% of eval papers.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 87% |
| checker pass (sampled) | 76% | 33% |
| checker pass (sampled top-k 20 / top-p 0.95, as in GRPO training) | — | 78% |
| method_ok (sampled) | 77% | 36% |
| mean words (greedy) | 45.0 | 43.3 |
| mean RM score (greedy) | 2.16 | 3.17 |
| KL from SFT (per token, own samples) | 0 | 0.523 |
| Haiku prefers this over SFT | — | 62% |
| RM prefers this over SFT | — | 83% |

## Training curve
| iter | RM reward | KL | avg tokens |
|---|---|---|---|
| 5 | 1.96 | 0.025 | 60.3 |
| 25 | 1.23 | 0.293 | 63.0 |
| 45 | 2.12 | 0.327 | 64.3 |
| 65 | 2.15 | 0.256 | 58.4 |
| 85 | 2.69 | 0.254 | 62.2 |
| 105 | 1.69 | 0.302 | 62.5 |
| 125 | 2.13 | 0.255 | 62.8 |
| 145 | 2.42 | 0.186 | 63.3 |
| 165 | 2.66 | 0.236 | 65.1 |
| 185 | 2.04 | 0.219 | 63.4 |
| 205 | 2.41 | 0.222 | 60.7 |
| 225 | 2.08 | 0.201 | 63.5 |
| 245 | 2.05 | 0.213 | 63.9 |
| 265 | 2.24 | 0.195 | 60.6 |
| 285 | 2.92 | 0.202 | 58.1 |
| 305 | 2.61 | 0.247 | 63.5 |
| 325 | 2.32 | 0.225 | 58.7 |
| 345 | 2.04 | 0.220 | 58.5 |
| 365 | 2.81 | 0.268 | 61.8 |
| 385 | 2.35 | 0.238 | 63.1 |
| 400 | 3.00 | 0.223 | 60.8 |

## Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
RLHF (RM 2.47, judge ('B', 'B'))
```
- Language models can be tuned to produce more helpful outputs.
- The authors collect many labeled outputs, then fine-tune GPT-3 on them.
- They also build a ranking dataset to test which outputs are most helpful.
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
RLHF (RM 3.14, judge ('A', 'A'))
```
- Large language models are often tuned to match human preferences, which is hard to collect.
- Existing methods fit a reward model, then fine-tune the model to get high scores.
- The new method uses a simpler classification loss, so the model learns to predict the reward.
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
RLHF (RM 3.77, judge ('A', 'A'))
```
- DeepSeekMath 7B is a model that scores high on math benchmarks.
- It scores 51.7% on the MATH benchmark without using external tools.
- It improves memory usage with GRPO, a variant of PPO.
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
RLHF (RM 3.51, judge ('A', 'A'))
```
- This paper studies reinforcement learning, where a agent learns to perform tasks.
- It proposes a new objective function that allows multiple epochs of updates.
- It beats other online methods, is easier to implement, and works on robotics and Atari games.
Key method: proximal policy optimization
```