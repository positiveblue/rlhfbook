# Test 5 — room for RL after SFT (143 Haiku demos, 40 iters)

**Verdict: PASS** — sampled pass 75% (target 40–80%), groups with mixed pass/fail 60% (target: most).

| metric | value |
|---|---|
| iters | 40 |
| n_demos | 143 |
| greedy_pass | 0.88 |
| sampled_pass | 0.75 |
| mixed_groups_binary | 0.60 |
| mixed_groups_fractional | 0.60 |
| sampled_format_ok | 0.99 |
| sampled_bullets_ok | 0.99 |
| sampled_method_ok | 0.76 |
| sampled_words_ok | 0.99 |
| sampled_mean_words | 45.21 |

Passes per 8-sample group (histogram): 0/8: 5, 1/8: 1, 2/8: 1, 3/8: 3, 4/8: 1, 5/8: 4, 6/8: 10, 7/8: 16, 8/8: 19

## Training language models to follow instructions with human feedback
greedy {'n_bullets': 3, 'words': 52, 'method': 'InstructGPT', 'bullets_ok': True, 'method_ok': True, 'words_ok': True, 'format_ok': True, 'pass': True, 'n_constraints': 4}
```
- Language models are often tuned to predict which of many answers is better, not only one answer.
- Human raters can be used to fine-tune models, collecting judge rankings and correct answers.
- The resulting models, InstructGPT, are tuned to predict which of the judged answers is better.
Key method: InstructGPT
```
sample 0
```
- Language models are often designed to produce many outputs, none of which fit human intent.
- This paper fine-tunes GPT-3 on its own rankings, then builds a dataset from real human-labeled outputs.
- The model also better respects truth, reduces toxic outputs, and barely predicts public NLP tasks.
Key method: Instruct GPT
```

## Direct Preference Optimization: Your Language Model is Secretly a Reward Model
greedy {'n_bullets': 3, 'words': 50, 'method': 'Direct Preference Optimization', 'bullets_ok': True, 'method_ok': True, 'words_ok': True, 'format_ok': True, 'pass': True, 'n_constraints': 4}
```
- Language models are often tuned to behave better, not to be tuned to behave better.
- Existing methods estimate a reward model from human labels, then fine-tune the model.
- This paper proposes a simpler approach: a direct reward model and a classification loss.
Key method: Direct Preference Optimization
```
sample 0
```
- Large language models are often trained on their own outputs, making steering them harder.
- RLHF needs human labels, which is inconsistent and unreliable.
- DPO uses only classification loss, without sampling from the model.
Key method: Direct Preference Optimization
```

## DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
greedy {'n_bullets': 3, 'words': 40, 'method': 'GRPO', 'bullets_ok': True, 'method_ok': True, 'words_ok': True, 'format_ok': True, 'pass': True, 'n_constraints': 4}
```
- DeepSeekMath is a model that scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
- It scores answers to math problems, and scores answers to math problems.
Key method: GRPO
```
sample 0
```
- DeepSeekMath scores AI answerbots on-choice math benchmarks.
- It trains on the same web sources, so circular citations are less likely.
- It uses GRPO, a variant of PPO, to reduce RAM per token, so teachers use it.
Key method: GRPO
```

## Proximal Policy Optimization Algorithms
greedy {'n_bullets': 3, 'words': 44, 'method': 'proximal policy optimization', 'bullets_ok': True, 'method_ok': True, 'words_ok': True, 'format_ok': True, 'pass': True, 'n_constraints': 4}
```
- Reinforcement learning usually updates the policy per data point, which is slow.
- This paper proposes a new objective function that allows many mini-batches.
- The resulting methods, PPO, are easier to implement than standard policy gradient methods.
Key method: proximal policy optimization
```
sample 0
```
- Reinforcement learning usually learns through trial and error, where only a partial improvement counts.
- PPO alternates between sampling many novated actions, then estimating a whole reward.
- It compactly adds the older policy into the update, reducing per-pair-labeled data.
Key method: proximal policy optimization
```
