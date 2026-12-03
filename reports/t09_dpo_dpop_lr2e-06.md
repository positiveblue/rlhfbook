# Test 9 — DPO (dpop) on Haiku preferences (beta=0.1, lr 2e-06, ref = SFT)

**Verdict: PASS** — Haiku prefers DPO over SFT in 70% of eval papers; sampled checker pass 76% → 79%.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 85% |
| checker pass (sampled) | 76% | 79% |
| method_ok (sampled) | 77% | 83% |
| mean words (greedy) | 45.0 | 47.0 |
| mean RM score (greedy) | 2.16 | 3.07 |
| KL from SFT (per token, own samples) | 0 | 0.083 |
| Haiku prefers this over SFT | — | 70% |
| RM prefers this over SFT | — | 73% |

## Training log (excerpt)
```
Iter 1: Val loss 0.704, Val chosen reward -0.010, Val rejected reward 0.010, Val accuracy 0.256, Val margin -0.020, Val took 5.444s
Iter 10: loss 0.695, chosen_r 0.005, rejected_r 0.007, acc 0.300, margin -0.002, lr 2.000e-06, it/s 0.697, tok/s 180.128, peak_mem 14.079GB
Iter 20: loss 0.620, chosen_r 0.060, rejected_r -0.162, acc 0.800, margin 0.223, lr 2.000e-06, it/s 0.732, tok/s 183.861, peak_mem 14.738GB
...
Iter 530: loss 0.508, chosen_r -0.429, rejected_r -1.140, acc 0.800, margin 0.711, lr 2.000e-06, it/s 0.694, tok/s 179.000, peak_mem 16.658GB
Iter 540: loss 0.407, chosen_r -0.292, rejected_r -1.270, acc 0.900, margin 0.978, lr 2.000e-06, it/s 0.714, tok/s 180.618, peak_mem 16.658GB
Iter 550: loss 0.295, chosen_r -0.163, rejected_r -1.458, acc 1.000, margin 1.296, lr 2.000e-06, it/s 0.686, tok/s 175.740, peak_mem 16.659GB
Iter 560: loss 0.567, chosen_r -0.731, rejected_r -1.265, acc 0.800, margin 0.535, lr 2.000e-06, it/s 0.724, tok/s 190.343, peak_mem 16.659GB
Iter 569: Val loss 0.511, Val chosen reward -0.607, Val rejected reward -1.081, Val accuracy 1.000, Val margin 0.473, Val took 5.495s
Iter 569: loss 0.212, chosen_r 0.087, rejected_r -1.737, acc 1.000, margin 1.823, lr 2.000e-06, it/s 7.979, tok/s 1839.265, peak_mem 16.659GB
```

## Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
DPO (RM 1.92, judge ('B', 'B'))
```
- Language models are often tuned to predict, not to reason well.
- This paper pairs many model outputs with human raters, then fine-tunes them.
- The resulting models, InstructGPT, are judged more truthful and less toxic than baseline models.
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
DPO (RM 2.37, judge ('A', 'B'))
```
- Large language models are often tuned to behave better, not to learn more.
- Existing methods estimate a reward model from human labels, then fine-tune it.
- This paper proposes a simpler approach: a direct reward model and a classification loss.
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
DPO (RM -1.08, judge ('A', 'A'))
```
- DeepSeekMath 7B is a language model that scores answers to math problems.
- It scores answers to math problems, comparing other models' scores.
- It scores answers to math problems, comparing other models' scores.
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
DPO (RM 3.88, judge ('A', 'A'))
```
- Reinforcement learning usually updates only one data point per sample.
- This paper proposes a new objective function that allows multiple minibatch updates.
- It works with simpler code, beats other online methods in practice, and covers many tasks.
Key method: proximal policy optimization
```