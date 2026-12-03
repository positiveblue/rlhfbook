# Test 11 — GRPO, reward=rm_gated, beta=0.1, group=8, adv=nostd, loss=grpo (KL ref = SFT)

Train reward 2.00 → 3.62 over 400 iters; Haiku prefers it over SFT in 76% of eval papers.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 82% |
| checker pass (sampled) | 76% | 75% |
| checker pass (sampled top-k 20 / top-p 0.95, as in GRPO training) | — | 79% |
| method_ok (sampled) | 77% | 82% |
| mean words (greedy) | 45.0 | 49.7 |
| mean RM score (greedy) | 2.16 | 4.04 |
| KL from SFT (per token, own samples) | 0 | 0.657 |
| Haiku prefers this over SFT | — | 76% |
| RM prefers this over SFT | — | 97% |

## Training curve
| iter | RM reward | KL | avg tokens |
|---|---|---|---|
| 5 | 2.00 | 0.035 | 57.3 |
| 25 | 1.59 | 0.463 | 65.2 |
| 45 | 1.38 | 0.570 | 68.8 |
| 65 | 2.28 | 0.483 | 62.5 |
| 85 | 3.06 | 0.524 | 71.2 |
| 105 | 2.60 | 0.558 | 62.3 |
| 125 | 2.90 | 0.464 | 65.9 |
| 145 | 2.21 | 0.434 | 63.4 |
| 165 | 2.89 | 0.427 | 65.3 |
| 185 | 1.84 | 0.473 | 69.6 |
| 205 | 2.02 | 0.435 | 63.1 |
| 225 | 2.29 | 0.497 | 61.8 |
| 245 | 2.60 | 0.517 | 55.7 |
| 265 | 1.79 | 0.496 | 57.4 |
| 285 | 2.26 | 0.473 | 60.5 |
| 305 | 1.83 | 0.607 | 64.1 |
| 325 | 2.92 | 0.663 | 60.8 |
| 345 | 1.94 | 1.870 | 74.2 |
| 365 | 3.80 | 0.517 | 62.3 |
| 385 | 3.59 | 0.635 | 61.6 |
| 400 | 3.62 | 0.600 | 66.9 |

## Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
RLHF (RM 3.68, judge ('A', 'A'))
```
- Making models bigger doesn't make them better at following user intent.
- This paper fine-tunes models using human labeler demonstrations and rankings.
- It produces models that are more truthful and less toxic, while not losing performance.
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
RLHF (RM 4.33, judge ('A', 'B'))
```
- LLMs learn broad world knowledge, but struggle to control behavior precisely.
- Existing methods collect human labels, then fine‑tune to align with those preferences.
- This paper introduces a new reward model, so the problem can be solved in closed form.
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
RLHF (RM 4.19, judge ('A', 'A'))
```
- Math reasoning is hard for language models, so this paper pre‑pounds 120B math tokens from the web.
- It introduces a variant of PPO that improves reasoning while using less memory.
- The data selection pipeline and GRPO together give it a score close to Gemini-Ultra.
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
RLHF (RM 4.93, judge ('A', 'A'))
```
- The new methods alternate between sampling data, and optimizing a surrogate objective function.
- Standard methods update only once per data sample; this new method updates multiple epochs per sample.
- It is simpler to implement, more general, and has better sample complexity.
Key method: proximal policy optimization (PPO)
```