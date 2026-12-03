# Test 5 — room for RL after SFT (143 Haiku demos, 120 iters)

**Verdict: FAIL** — sampled pass 74% (target 40–80%), groups with mixed pass/fail 43% (target: most).

| metric | value |
|---|---|
| iters | 120 |
| n_demos | 143 |
| greedy_pass | 0.77 |
| sampled_pass | 0.74 |
| mixed_groups_binary | 0.43 |
| mixed_groups_fractional | 0.52 |
| sampled_format_ok | 0.95 |
| sampled_bullets_ok | 0.99 |
| sampled_method_ok | 0.78 |
| sampled_words_ok | 0.96 |
| sampled_mean_words | 48.32 |

Passes per 8-sample group (histogram): 0/8: 7, 1/8: 2, 2/8: 1, 3/8: 3, 4/8: 2, 5/8: 2, 6/8: 5, 7/8: 11, 8/8: 27

## Training language models to follow instructions with human feedback
greedy {'n_bullets': 3, 'words': 44, 'method': 'InstructGPT', 'bullets_ok': True, 'method_ok': True, 'words_ok': True, 'format_ok': True, 'pass': True, 'n_constraints': 4}
```
- Language models can be misaligned, producing harmful or useless answers.
- The authors build a dataset of labeler-written prompts, then fine-tune it with human feedback.
- They also train on rankings of model answers, improving accuracy with little human intervention.
Key method: InstructGPT
```
sample 0
```
- Language models might be a different personality.
- The authors find this by comparing answers from human-written prompts to what models do.
- They fine-tune the model with human feedback, improving it to follow user goals.
Key method: InstructGPT
```

## Direct Preference Optimization: Your Language Model is Secretly a Reward Model
greedy {'n_bullets': 3, 'words': 48, 'method': 'Direct Preference Optimization', 'bullets_ok': True, 'method_ok': True, 'words_ok': True, 'format_ok': True, 'pass': True, 'n_constraints': 4}
```
- Large language models learn from human preferences but struggle to be steered.
- Existing methods train a reward model then fine-tune, often needing retraining.
- The new method, DPO, learns from a simple "A is better than B" comparison, with no retraining.
Key method: Direct Preference Optimization
```
sample 0
```
- Large language models learn from humans, but must be steered well.
- Existing methods train an reward model and fine-tune with RLHF, then get poor results.
- This paper reengineering RLHF into a closed-form rule, and racing it against PPO.
Key method: Direct Preference Optimization
```

## DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
greedy {'n_bullets': 3, 'words': 46, 'method': 'GRPO', 'bullets_ok': True, 'method_ok': True, 'words_ok': True, 'format_ok': True, 'pass': True, 'n_constraints': 4}
```
- DeepSeekMath is a model that scores math reasoning, using only web text and natural language.
- It is trained on a large text collection, not just the math content.
- The authors also used GRPO, a variant of PPO, for memory management.
Key method: GRPO
```
sample 0
```
- DeepSeekMath is a common-crawl dataset of math reasoning.
- It peer-founded a model that beats Gemini-Ultra on math, performing close to them.
- The authors also improve memory with GRPO, a variant of PPO.
Key method: GRPO
```

## Proximal Policy Optimization Algorithms
greedy {'n_bullets': 3, 'words': 45, 'method': 'proximal policy optimization (PPO)', 'bullets_ok': True, 'method_ok': True, 'words_ok': True, 'format_ok': True, 'pass': True, 'n_constraints': 4}
```
- PPO is a simple online method that improves by trial-and-error.
- It samples from the environment, gets a reward, and updates a surrogate.
- The authors use this per-epoch method, not just per data sample, which is better.
Key method: proximal policy optimization (PPO)
```
sample 0
```
- The paper proposes a new policy gradient method that flips between sampling from the environment and tuning.
- Standard methods update one estimate per draw, this new method does more updates.
- It matches TRPO in accuracy, yet needs fewer training cycles, making it easier to implement.
Key method: PPO
```
