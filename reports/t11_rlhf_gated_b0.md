# Test 11 — GRPO, reward=rm_gated, beta=0.0, group=8, adv=mean/std, loss=grpo (KL ref = SFT)

Train reward 1.77 → 3.34 over 400 iters; Haiku prefers it over SFT in 63% of eval papers.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 82% |
| checker pass (sampled) | 76% | 48% |
| checker pass (sampled top-k 20 / top-p 0.95, as in GRPO training) | — | 58% |
| method_ok (sampled) | 77% | 48% |
| mean words (greedy) | 45.0 | 40.3 |
| mean RM score (greedy) | 2.16 | 4.23 |
| KL from SFT (per token, own samples) | 0 | 1.950 |
| Haiku prefers this over SFT | — | 63% |
| RM prefers this over SFT | — | 95% |

## Training curve
| iter | RM reward | KL | avg tokens |
|---|---|---|---|
| 5 | 1.77 | 0.000 | 58.5 |
| 25 | 1.23 | 0.000 | 77.8 |
| 45 | 3.07 | 0.000 | 65.4 |
| 65 | 3.42 | 0.000 | 64.0 |
| 85 | 3.63 | 0.000 | 64.6 |
| 105 | 4.52 | 0.000 | 62.7 |
| 125 | 3.65 | 0.000 | 75.9 |
| 145 | 1.91 | 0.000 | 99.6 |
| 165 | 4.33 | 0.000 | 67.9 |
| 185 | 2.40 | 0.000 | 70.6 |
| 205 | 2.97 | 0.000 | 60.6 |
| 225 | 3.72 | 0.000 | 70.0 |
| 245 | 2.86 | 0.000 | 72.8 |
| 265 | 2.54 | 0.000 | 58.7 |
| 285 | 2.95 | 0.000 | 56.0 |
| 305 | 2.37 | 0.000 | 74.6 |
| 325 | -1.84 | 0.000 | 106.4 |
| 345 | 2.20 | 0.000 | 67.5 |
| 365 | 2.58 | 0.000 | 74.8 |
| 385 | 4.33 | 0.000 | 60.8 |
| 400 | 3.34 | 0.000 | 66.9 |

## Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
RLHF (RM 3.12, judge ('B', 'B'))
```
- InstructGPT achieves improvements in truthfulness and reduces toxic output.
- Minimal performance regressions on public NLP datasets.
- Even though InstructGPT still makes simple mistakes.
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
RLHF (RM 4.44, judge ('A', 'A'))
```
- DPO extracts the corresponding optimal policy in closed form, so no sampling from the LM.
- Fine-tuning with DPO avoids drifting too far from the original model.
- Simple, with no need for sampling from the LM.
Key method: Direct Preference (DPO)
```

## DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
SFT (RM -1.25)
```
- DeepSeekMath is a model that scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
Key method: GRPO
```
RLHF (RM 4.36, judge ('A', 'A'))
```
- DeepSeekMath 7B utilizes significant potential of publicly available web data.
- Group Relative Policy Optimization, a variant of Proximal Policy (PPO), enhances mathematical reasoning.
- Memory usage of PPO is optimized.
Key method: Group Relative Policy (GRPO)
```

## Proximal Policy Optimization Algorithms
SFT (RM 4.02)
```
- Reinforcement learning usually updates the policy per data point, which is slow.
- This paper proposes a new objective function that allows many mini-batches.
- The resulting methods, PPO, are easier to implement than standard policy gradient methods.
Key method: proximal policy optimization
```
RLHF (RM 4.50, judge ('B', 'B'))
```
- PPO alternates between sampling through interaction with the environment.
- Surrogate objective function uses stochastic gradient ascent, enabling multiple epochs of minibatch updates.
- More general, and have better sample complexity.
Key method: proximal policy (PPO)
```