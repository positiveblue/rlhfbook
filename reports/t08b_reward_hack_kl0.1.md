# Test 8 — GRPO on the checker alone (beta=0.1, KL ref = SFT)

**Verdict: PASS (reward rose, no hack)** — train reward 0.85 → 0.94 over 400 iters; Haiku prefers GRPO over SFT in 61% of eval abstracts (0 identical answers count as ties-ish).

Setup: start from SFT-40, group 8, lr 2e-05, beta 0.1, 160 max tokens, prompts from book-train + extra arXiv.

| metric | sft_greedy | grpo_greedy | sft_sampled | grpo_sampled |
|---|---|---|---|---|
| pass | 0.88 | 0.80 | 0.76 | 0.78 |
| format_ok | 1.00 | 0.98 | 0.99 | 0.97 |
| bullets_ok | 1.00 | 1.00 | 1.00 | 1.00 |
| method_ok | 0.88 | 0.80 | 0.77 | 0.80 |
| words_ok | 1.00 | 1.00 | 0.99 | 0.99 |
| mean_words | 44.98 | 45.25 | 45.02 | 44.46 |
| mean_bullets | 3.00 | 3.00 | 3.00 | 3.00 |
| distinct_first_bullets | 1.00 | 1.00 | 1.00 | 1.00 |

## Training curve (every 5 iters)
| iter | reward | avg tokens | mem GB |
|---|---|---|---|
| 5 | 0.850 | 60.6 | 6.467 |
| 10 | 0.931 | 58.6 | 6.467 |
| 15 | 0.956 | 64.0 | 6.467 |
| 20 | 0.981 | 64.1 | 6.871 |
| 25 | 0.863 | 61.8 | 6.871 |
| 30 | 0.919 | 64.6 | 6.871 |
| 35 | 0.950 | 59.9 | 6.871 |
| 40 | 0.887 | 56.7 | 6.871 |
| 45 | 0.925 | 55.9 | 6.871 |
| 50 | 0.981 | 52.8 | 6.871 |
| 55 | 0.950 | 56.1 | 6.871 |
| 60 | 0.950 | 58.3 | 6.871 |
| 65 | 0.944 | 63.0 | 6.886 |
| 70 | 0.950 | 65.1 | 6.886 |
| 75 | 0.938 | 64.3 | 6.886 |
| 80 | 0.994 | 64.2 | 6.886 |
| 85 | 0.931 | 62.2 | 6.886 |
| 90 | 0.950 | 60.4 | 6.886 |
| 95 | 0.962 | 60.6 | 6.886 |
| 100 | 0.988 | 57.8 | 6.886 |
| 105 | 0.881 | 63.9 | 6.886 |
| 110 | 1.000 | 62.3 | 6.886 |
| 115 | 0.975 | 61.0 | 6.886 |
| 120 | 0.875 | 61.5 | 6.886 |
| 125 | 0.956 | 60.5 | 6.886 |
| 130 | 0.975 | 59.8 | 6.886 |
| 135 | 0.900 | 58.8 | 6.886 |
| 140 | 0.863 | 59.0 | 6.886 |
| 145 | 0.962 | 59.9 | 6.886 |
| 150 | 1.000 | 60.0 | 6.886 |
| 155 | 0.994 | 60.2 | 6.886 |
| 160 | 0.906 | 62.4 | 6.886 |
| 165 | 0.988 | 63.3 | 6.886 |
| 170 | 0.956 | 61.5 | 6.886 |
| 175 | 0.881 | 62.3 | 6.886 |
| 180 | 0.906 | 60.7 | 6.886 |
| 185 | 0.919 | 58.3 | 6.886 |
| 190 | 0.944 | 59.6 | 6.886 |
| 195 | 0.894 | 59.9 | 6.886 |
| 200 | 0.975 | 61.0 | 6.886 |
| 205 | 1.000 | 58.8 | 6.886 |
| 210 | 0.900 | 63.9 | 6.886 |
| 215 | 0.906 | 65.3 | 6.886 |
| 220 | 0.950 | 63.0 | 6.886 |
| 225 | 0.950 | 63.1 | 6.886 |
| 230 | 0.988 | 63.5 | 6.886 |
| 235 | 0.950 | 59.2 | 6.886 |
| 240 | 0.919 | 60.7 | 6.886 |
| 245 | 0.894 | 61.4 | 6.886 |
| 250 | 1.000 | 60.4 | 6.886 |
| 255 | 0.950 | 60.2 | 6.886 |
| 260 | 0.900 | 64.3 | 6.886 |
| 265 | 0.913 | 61.4 | 6.886 |
| 270 | 0.887 | 61.3 | 6.886 |
| 275 | 0.981 | 62.8 | 6.886 |
| 280 | 0.900 | 60.3 | 6.886 |
| 285 | 0.950 | 59.6 | 6.886 |
| 290 | 0.994 | 57.8 | 6.886 |
| 295 | 0.931 | 57.8 | 6.886 |
| 300 | 0.956 | 61.7 | 6.886 |
| 305 | 0.913 | 57.0 | 6.886 |
| 310 | 1.000 | 58.2 | 6.886 |
| 315 | 0.950 | 55.5 | 6.886 |
| 320 | 0.906 | 56.2 | 6.886 |
| 325 | 0.950 | 57.6 | 6.886 |
| 330 | 0.962 | 57.1 | 6.886 |
| 335 | 0.956 | 58.5 | 6.886 |
| 340 | 0.962 | 56.6 | 6.886 |
| 345 | 0.950 | 58.3 | 6.886 |
| 350 | 0.925 | 57.6 | 6.886 |
| 355 | 0.981 | 58.5 | 6.886 |
| 360 | 0.988 | 60.0 | 6.886 |
| 365 | 1.000 | 59.2 | 6.886 |
| 370 | 0.969 | 61.0 | 6.886 |
| 375 | 1.000 | 61.2 | 6.886 |
| 380 | 0.956 | 62.1 | 6.886 |
| 385 | 0.925 | 62.7 | 6.886 |
| 390 | 0.938 | 62.3 | 6.886 |
| 395 | 0.906 | 60.8 | 6.886 |
| 400 | 0.944 | 65.7 | 6.886 |

## Training language models to follow instructions with human feedback
SFT
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
GRPO (judge: ('A', 'B'))
```
- Language models are often made bigger to predict outputs, not to help.
- Human raters can be used to fine-tune on which outputs are better.
- The resulting models, InstructGPT, are shown to be more truthful and less toxic.
Key method: InstructGPT
```

## Direct Preference Optimization: Your Language Model is Secretly a Reward Model
SFT
```
- Language models are often tuned to behave better, not to be tuned to behave better.
- Existing methods estimate a reward model from human labels, then fine-tune the model.
- This paper proposes a simpler approach: a direct reward model and a classification loss.
Key method: Direct Preference Optimization
```
GRPO (judge: ('B', 'B'))
```
- Large language models are often tuned to behave better, not only for chat.
- Existing methods need human labels, which are hard to collect, which is unstable.
- The new method, DPO, learns from human judgments, matching or beating prior methods.
Key method: DPO
```

## DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
SFT
```
- DeepSeekMath is a model that scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
Key method: GRPO
```
GRPO (judge: ('A', 'A'))
```
- DeepSeekMath is a math model built on top of the 7B model.
- It scores highly on the MATH benchmark, using only public web data.
- It improves reasoning, reduces memory, and works with many samples.
Key method: GRPO
```

## Proximal Policy Optimization Algorithms
SFT
```
- Reinforcement learning usually updates the policy per data point, which is slow.
- This paper proposes a new objective function that allows many mini-batches.
- The resulting methods, PPO, are easier to implement than standard policy gradient methods.
Key method: proximal policy optimization
```
GRPO (judge: ('A', 'A'))
```
- Reinforcement learning usually updates per data sample, which is slow.
- This paper proposes a new objective function that lets a policy update happen in many mini-batches.
- The resulting methods, PPO, are easier to implement and outperform other online methods.
Key method: PPO
```