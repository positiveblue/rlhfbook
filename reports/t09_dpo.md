# Test 9 — DPO on Haiku preferences (beta=0.1, lr 1e-05, ref = SFT)

**Verdict: CHECK** — Haiku prefers DPO over SFT in 34% of eval papers; sampled checker pass 76% → 12%.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 18% |
| checker pass (sampled) | 76% | 12% |
| method_ok (sampled) | 77% | 55% |
| mean words (greedy) | 45.0 | 87.3 |
| mean RM score (greedy) | 2.16 | 1.90 |
| Haiku prefers this over SFT | — | 34% |
| RM prefers this over SFT | — | 45% |

## Training log (excerpt)
```
Iter 1: Val loss 0.704, Val chosen reward -0.010, Val rejected reward 0.010, Val accuracy 0.256, Val margin -0.020, Val took 5.424s
Iter 10: loss 0.698, chosen_r -0.145, rejected_r -0.148, acc 0.400, margin 0.003, lr 1.000e-05, it/s 0.694, tok/s 179.500, peak_mem 14.079GB
Iter 20: loss 0.605, chosen_r -0.721, rejected_r -1.724, acc 0.600, margin 1.003, lr 1.000e-05, it/s 0.731, tok/s 183.709, peak_mem 14.738GB
...
Iter 530: loss 0.321, chosen_r -2.245, rejected_r -5.564, acc 0.900, margin 3.319, lr 1.000e-05, it/s 0.686, tok/s 176.928, peak_mem 16.658GB
Iter 540: loss 0.301, chosen_r -2.067, rejected_r -5.565, acc 0.900, margin 3.498, lr 1.000e-05, it/s 0.706, tok/s 178.383, peak_mem 16.658GB
Iter 550: loss 0.082, chosen_r -2.099, rejected_r -5.968, acc 1.000, margin 3.870, lr 1.000e-05, it/s 0.666, tok/s 170.766, peak_mem 16.660GB
Iter 560: loss 0.529, chosen_r -3.596, rejected_r -5.411, acc 0.700, margin 1.816, lr 1.000e-05, it/s 0.694, tok/s 182.484, peak_mem 16.660GB
Iter 569: Val loss 0.376, Val chosen reward -4.101, Val rejected reward -5.207, Val accuracy 1.000, Val margin 1.106, Val took 5.627s
Iter 569: loss 0.083, chosen_r -1.765, rejected_r -7.950, acc 1.000, margin 6.186, lr 1.000e-05, it/s 7.778, tok/s 1792.730, peak_mem 16.660GB
```

## Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
DPO (RM 3.07, judge ('B', 'B'))
```
- Language models can generate outputs that are toxic, untruthful, or helpful, even when fine-tuned.
- This paper fine-tunes GPT-3 and GPT-3 models to rank other models' outputs, improving truthfulness and reducing toxicity.
- It also finds that fine-tuning with human feedback, rather than only human-written prompts, works best on public NLP tasks.
Key method: supervised reinforcement learning from human feedback
```

## Direct Preference Optimization: Your Language Model is Secretly a Reward Model
SFT (RM 1.73)
```
- Language models are often tuned to behave better, not to be tuned to behave better.
- Existing methods estimate a reward model from human labels, then fine-tune the model.
- This paper proposes a simpler approach: a direct reward model and a classification loss.
Key method: Direct Preference Optimization
```
DPO (RM 1.80, judge ('B', 'B'))
```
- Large language models are trained to answer questions, compare answers, and reason, but struggle to steer precisely.
- Existing methods first build a reward model from human preferences, then fine-tune the model.
- This paper's new reward model is derived directly from human comparisons, so RLHF can be solved analytically.
Key method: Direct Preference Optimization (DPO)
Key method: Direct Preference Optimization (DPO)
Key method: Direct Preference Optimization (DPO)
Key method: Direct Preference Optimization (DPO)
Key method: Direct Preference Optimization (DPO)
Key method: Direct Preference Optimization (DPO)
Key method: Direct Preference Optimization (DPO)
Key method: Direct Preference Optimization (DPO)
Key method: Direct
```

## DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
SFT (RM -1.25)
```
- DeepSeekMath is a model that scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
Key method: GRPO
```
DPO (RM 1.12, judge ('A', 'A'))
```
- DeepSeekMath 7B is a language model that reasons mathematically, using publicly available web data.
- It improves PPO, a reinforcement learning method, so it uses only math tokens, not coding.
- It scores highly on MATH benchmarks, comparable to Gemini-Ultra and GPT-4.
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method: GRPO
Key method:
```

## Proximal Policy Optimization Algorithms
SFT (RM 4.02)
```
- Reinforcement learning usually updates the policy per data point, which is slow.
- This paper proposes a new objective function that allows many mini-batches.
- The resulting methods, PPO, are easier to implement than standard policy gradient methods.
Key method: proximal policy optimization
```
DPO (RM 4.64, judge ('B', 'B'))
```
- This paper builds reinforcement learning methods that alternate sampling from interaction with the environment, then optimizing a surrogate function.
- It proposes PPO, which updates only when new data, making it easier to implement.
- It beats other online methods in sample complexity, is simpler, and works on robotics and games.
Key method: proximal policy optimization (PPO)
```