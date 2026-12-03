# Test 11 — GRPO, reward=rm, beta=0.1, group=8, adv=mean/std, loss=grpo (KL ref = SFT)

Train reward 1.96 → 2.34 over 400 iters; Haiku prefers it over SFT in 82% of eval papers.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 83% |
| checker pass (sampled) | 76% | 23% |
| method_ok (sampled) | 77% | 23% |
| mean words (greedy) | 45.0 | 46.5 |
| mean RM score (greedy) | 2.16 | 4.02 |
| KL from SFT (per token, own samples) | 0 | 0.786 |
| Haiku prefers this over SFT | — | 82% |
| RM prefers this over SFT | — | 95% |

## Training curve
| iter | RM reward | KL | avg tokens |
|---|---|---|---|
| 5 | 1.96 | 0.026 | 59.7 |
| 25 | 3.54 | 0.426 | 67.7 |
| 45 | 3.84 | 0.639 | 101.4 |
| 65 | 3.29 | 0.685 | 144.4 |
| 85 | 2.74 | 0.704 | 129.6 |
| 105 | 2.28 | 0.626 | 149.6 |
| 125 | 1.89 | 0.581 | 145.6 |
| 145 | 3.21 | 0.534 | 121.2 |
| 165 | 3.31 | 0.654 | 134.3 |
| 185 | 2.70 | 0.602 | 145.6 |
| 205 | 2.63 | 0.906 | 96.1 |
| 225 | 3.64 | 0.918 | 128.3 |
| 245 | 4.21 | 0.598 | 138.8 |
| 265 | 4.21 | 0.582 | 101.5 |
| 285 | 3.39 | 0.564 | 140.3 |
| 305 | 2.01 | 1.017 | 133.9 |
| 325 | 4.34 | 0.714 | 119.4 |
| 345 | 3.09 | 0.933 | 66.8 |
| 365 | 3.79 | 0.674 | 66.8 |
| 385 | 2.48 | 2.418 | 81.4 |
| 400 | 2.34 | 2.687 | 81.8 |

## Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
RLHF (RM 3.85, judge ('A', 'A'))
```
- Language models are often tuned to generate outputs that are untruthful, toxic, or not helpful.
- This paper collects human-written prompts and rankings, then fine-tunes GPT-3.
- Results show that 1.3B models are preferred to 175B models, despite fewer parameters.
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
RLHF (RM 4.47, judge ('A', 'A'))
```
- Large language models learn broad world knowledge, but struggle with precise control.
- Existing methods collect human labels, then fine-tune an unsupervised model.
- The new method, Direct Preference Optimization, extracts an optimal policy in closed form.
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
RLHF (RM 3.66, judge ('A', 'A'))
```
- Mathematical reasoning is hard for language models, but this paper trains a 7B model on 120B math-related tokens.
- It scores 51.7% on a competition benchmark without external tools, approaching Gemini-Ultra.
- The reasoning comes from self-consistency over 64 samples, and it improves memory usage.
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
RLHF (RM 4.70, judge ('A', 'B'))
```
- This paper proposes a new family of policy gradient methods that alternate between sampling data through interaction with the environment and optimizing a surrogate objective function.
- Standard methods perform one update per data sample, which is limited; the new method allows multiple epochs of minibatch updates.
- It beats other online methods, is simpler to implement, and generally performs better empirically.
Key method: proximal policy optimization
```