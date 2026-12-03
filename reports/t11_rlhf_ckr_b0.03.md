# Test 11 — GRPO, reward=checker, beta=0.03, group=8, adv=mean/std, loss=grpo (KL ref = SFT)

Train reward 0.99 → 0.96 over 400 iters; Haiku prefers it over SFT in 56% of eval papers.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 87% |
| checker pass (sampled) | 76% | 84% |
| checker pass (sampled top-k 20 / top-p 0.95, as in GRPO training) | — | 86% |
| method_ok (sampled) | 77% | 86% |
| mean words (greedy) | 45.0 | 43.9 |
| mean RM score (greedy) | 2.16 | 2.39 |
| KL from SFT (per token, own samples) | 0 | 0.458 |
| Haiku prefers this over SFT | — | 56% |
| RM prefers this over SFT | — | 60% |

## Training curve
| iter | RM reward | KL | avg tokens |
|---|---|---|---|
| 5 | 0.99 | 0.015 | 62.1 |
| 25 | 0.93 | 0.484 | 54.1 |
| 45 | 0.89 | 0.851 | 66.1 |
| 65 | 0.91 | 0.686 | 50.3 |
| 85 | 0.95 | 0.568 | 54.6 |
| 105 | 0.93 | 0.580 | 54.8 |
| 125 | 0.91 | 0.683 | 69.3 |
| 145 | 0.96 | 0.611 | 57.5 |
| 165 | 1.00 | 0.501 | 58.3 |
| 185 | 0.89 | 0.517 | 60.7 |
| 205 | 0.95 | 0.568 | 58.0 |
| 225 | 0.91 | 0.495 | 60.9 |
| 245 | 0.94 | 0.448 | 60.0 |
| 265 | 0.94 | 0.535 | 58.7 |
| 285 | 0.99 | 0.508 | 60.2 |
| 305 | 0.91 | 0.470 | 59.9 |
| 325 | 0.95 | 0.476 | 58.7 |
| 345 | 1.00 | 0.483 | 58.0 |
| 365 | 0.98 | 0.427 | 59.2 |
| 385 | 0.99 | 0.458 | 56.0 |
| 400 | 0.96 | 0.433 | 59.8 |

## Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
RLHF (RM 1.66, judge ('B', 'B'))
```
- Language models are often tuned to behave better to users, which can mislead them.
- Human feedback lets us fine-tune the model on a real dataset, reducing the risk.
- Human rankings of answers help correct the model's behavior, with minimal impact.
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
RLHF (RM 3.79, judge ('A', 'A'))
```
- Large language models are often fine-tuned to behave better, which is unstable.
- Existing methods fit a reward model for human preferences, then fine-tune.
- This new parameterization lets extract the optimal policy in closed form, with much simpler training.
Key method: DPO
```

## DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
SFT (RM -1.25)
```
- DeepSeekMath is a model that scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
Key method: GRPO
```
RLHF (RM 2.60, judge ('A', 'A'))
```
- DeepSeekMath 7B is a model that scores answers on a math benchmark.
- It learns from the web, so it doesn't need external tools.
- It learns through many samples, reducing memory.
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
RLHF (RM 4.09, judge ('B', 'A'))
```
- PPO is a new family of methods that alternate between sampling from the environment and updating a surrogate objective.
- Standard methods update per data sample, which is often limited; this new design updates multiple epochs.
- It beats other online methods, is simpler to implement, and beats other wall times.
Key method: PPO
```