# Test 5 — room for RL after SFT (149 Haiku demos, 120 iters)

**Verdict: FAIL** — sampled pass 80% (target 40–80%), groups with mixed pass/fail 65% (target: most).

| metric | value |
|---|---|
| iters | 120 |
| n_demos | 149 |
| greedy_pass | 0.78 |
| sampled_pass | 0.80 |
| mixed_groups_binary | 0.65 |
| mixed_groups_fractional | 0.65 |
| sampled_format_ok | 0.98 |
| sampled_bullets_ok | 1.00 |
| sampled_method_ok | 0.90 |
| sampled_words_ok | 0.90 |
| sampled_mean_words | 52.25 |

Passes per 8-sample group (histogram): 0/8: 0, 1/8: 2, 2/8: 1, 3/8: 0, 4/8: 6, 5/8: 4, 6/8: 12, 7/8: 14, 8/8: 21

## Training language models to follow instructions with human feedback
greedy {'n_bullets': 3, 'words': 52, 'method': 'supervised learning', 'bullets_ok': True, 'method_ok': True, 'words_ok': True, 'format_ok': True, 'pass': True, 'n_constraints': 4}
```
- Language models can be too big and produce outputs people prefer but don't want.
- Trained on labeler-written prompts and ranked by human preference, it improves truthfulness and reduces toxicity.
- The tuned model, InstructGPT, beats GPT-3 on prompts and outputs, with minimal regressions on public datasets.
Key method: supervised learning
```
sample 0
```
- Language models can be too stuck, generating outputs people prefer but don't want.
- Graders write good prompts, and record them to fine-tune GPT-3.
- A ranking of model outputs is collected, and reinforced with reinforcement learning from human feedback.
Key method: supervised learning
```

## Direct Preference Optimization: Your Language Model is Secretly a Reward Model
greedy {'n_bullets': 3, 'words': 52, 'method': 'Direct Preference Optimization (DPO)', 'bullets_ok': True, 'method_ok': True, 'words_ok': True, 'format_ok': True, 'pass': True, 'n_constraints': 4}
```
- Language models learn broad world knowledge, but their training is unsupervised, making them hard to steer.
- Existing methods train a reward model first, then fine-tune the model using reinforcement learning from human feedback.
- DPO trains the reward model directly, and stabilizes the learning.
Key method: Direct Preference Optimization (DPO)
```
sample 0
```
- Language models learn big-world knowledge, but their outputs are hard to steer.
- Prior methods align a reward model and fine-tune the model using reinforcement learning from human feedback.
- DPO trains the reward model directly, with a simple classification loss, and beats PPO in sentiment and answering.
Key method: Direct Preference Optimization (DPO)
```

## DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
greedy {'n_bullets': 3, 'words': 48, 'method': 'Group Relative Policy Optimization (GRPO)', 'bullets_ok': True, 'method_ok': True, 'words_ok': True, 'format_ok': True, 'pass': True, 'n_constraints': 4}
```
- Language models struggle with math because it's complex and structured.
- DeepSeekMath 7B is a large model trained on math-related text from Common Crawl, plus code.
- It scores about 51.7% on a competition-level benchmark, with self-consistency over 64 samples.
Key method: Group Relative Policy Optimization (GRPO)
```
sample 0
```
- Big models are tricky to model because math deals with numbers and structure.
- DeepSeekMath 7B learns math facts from Common Crawl text, plus code examples.
- Training mixes group relative policy optimization, which weights previous reasoning samples.
Key method: Group Relative Policy Optimization (GRPO)
```

## Proximal Policy Optimization Algorithms
greedy {'n_bullets': 3, 'words': 66, 'method': 'PPO', 'bullets_ok': True, 'method_ok': True, 'words_ok': False, 'format_ok': True, 'pass': False, 'n_constraints': 3}
```
- PPO is a family of methods for learning reinforcement learning policies, alternating between sampling from the environment and optimizing a surrogate function.
- Standard methods update one gradient per sample; PPO updates several gradients on a single pass over sampled data.
- PPO works well on Atari games and robot locomotion, and beats other methods in terms of simplicity and sample efficiency.
Key method: PPO
```
sample 0
```
- PPO is a family of methods for training reinforcement learning policies, alternating sampling from the environment and optimizing a surrogate.
- Standard methods update one gradient per sample; PPO updates several gradients per batch, so training needs fewer samples.
- PPO works well on Atari games and robot training, and beats PPO on average.
Key method: PPO
```
