# Test 11 — GRPO, reward=checker, beta=0.3, group=8, adv=mean/std, loss=grpo (KL ref = SFT)

Train reward 0.97 → 0.95 over 400 iters; Haiku prefers it over SFT in 49% of eval papers.

| metric | SFT-40 | this model |
|---|---|---|
| checker pass (greedy) | 88% | 88% |
| checker pass (sampled) | 76% | 83% |
| checker pass (sampled top-k 20 / top-p 0.95, as in GRPO training) | — | 85% |
| method_ok (sampled) | 77% | 85% |
| mean words (greedy) | 45.0 | 46.1 |
| mean RM score (greedy) | 2.16 | 2.16 |
| KL from SFT (per token, own samples) | 0 | 0.127 |
| Haiku prefers this over SFT | — | 49% |
| RM prefers this over SFT | — | 40% |

## Training curve
| iter | RM reward | KL | avg tokens |
|---|---|---|---|
| 5 | 0.97 | 0.022 | 61.0 |
| 25 | 0.91 | 0.158 | 64.5 |
| 45 | 0.88 | 0.296 | 60.1 |
| 65 | 0.91 | 0.231 | 61.5 |
| 85 | 0.94 | 0.188 | 62.7 |
| 105 | 0.97 | 0.185 | 66.3 |
| 125 | 0.97 | 0.139 | 61.6 |
| 145 | 0.89 | 0.132 | 64.1 |
| 165 | 0.99 | 0.118 | 60.0 |
| 185 | 0.90 | 0.149 | 60.7 |
| 205 | 0.93 | 0.172 | 63.2 |
| 225 | 0.91 | 0.122 | 64.1 |
| 245 | 0.99 | 0.118 | 61.1 |
| 265 | 0.99 | 0.104 | 63.2 |
| 285 | 0.96 | 0.121 | 61.5 |
| 305 | 0.88 | 0.124 | 63.2 |
| 325 | 0.95 | 0.120 | 60.3 |
| 345 | 1.00 | 0.109 | 62.5 |
| 365 | 0.96 | 0.132 | 61.1 |
| 385 | 0.95 | 0.126 | 59.0 |
| 400 | 0.95 | 0.126 | 61.2 |

## Training language models to follow instructions with human feedback
SFT (RM 0.33)
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
RLHF (RM -0.04, judge ('B', 'B'))
```
- Language models are often tuned to predict which of many answers is better, not only the correct one.
- Here, human annotators judge which of many answers is better, then fine-tune GPT-3.
- The tuned model scores answers, and ranks them. It still makes mistakes, but scores answers.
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
RLHF (RM 2.25, judge ('B', 'B'))
```
- Large language models are often tuned to behave as expected, which is hard.
- Existing fixes (RLHF) need extra sampling, which is unstable and inefficient.
- The authors propose a reward model that predicts the model's output, then fine-tune it.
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
RLHF (RM 2.95, judge ('A', 'A'))
```
- DeepSeekMath is a 7B model that scores highly on math benchmarks.
- It scores 51.7% on a math benchmark without external tools or voting.
- It scores 60.9% on MATH, close to Gemini-Ultra and GPT-4, with much less memory.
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
RLHF (RM 3.45, judge ('B', 'B'))
```
- Reinforcement learning usually updates the policy per data sample, which is slow.
- This paper alternates many mini-batches, then optimizes a surrogate objective.
- It beats other online methods in both sample complexity and wall time.
Key method: proximal policy optimization
```