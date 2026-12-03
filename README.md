# RLHF Book Wrap Up: post-training a 0.8B model on a laptop

Material from the closing talk of the **LLM Reading Group** on Nathan Lambert's [RLHF Book](https://rlhfbook.com) (Vancouver, December 2026, presented by Jordi Montes).

The talk walks through the book's ideas and makes each one concrete by post-training a small model ourselves: **Qwen3.5-0.8B base**, LoRA everywhere, trained on one MacBook (M3 Max) with [mlx-lm](https://github.com/ml-explore/mlx-lm) and mlx-lm-lora.

- **Slides:** [`slides/rlhf-talk.pdf`](slides/rlhf-talk.pdf)
- **Speaker notes:** [`slides/speaker-notes.md`](slides/speaker-notes.md) (the sources and caveats behind every number)

## The task

> Explain this ML paper abstract to a newcomer in **at most 3 bullets**, then a line `Key method: <name>`, **at most 60 words**.

- **Prompts:** 330 papers from the RLHF Book's bibliography (abstracts from the arXiv API), split into 270 for training and **60 held out for evaluation**. The held-out set includes the classics (InstructGPT, DPO, PPO and others). Another ~2.7k on-topic arXiv abstracts supply the reward-model pairs and the RL prompts.
- **Rule checker** (`scripts/shared/task.py`) checks 1 to 3 bullets, ≤60 words, one clean `Key method:` line, and that the method matches a label from Claude Haiku. It's used both as a format metric and as a reward.
- **Quality**, on the 60 held-out papers:
  - **Haiku preference:** how often Claude Haiku prefers the model's answer over the SFT model's, judged in both orders.
  - **Made-up facts:** how often an answer says something the abstract doesn't, flagged by two separate judges (Haiku, plus a second independent judge, "Jev").
  - **Uncertainty:** bootstrap 95% intervals are in `reports/t22_bootstrap.md`. With 60 papers, differences under ~10 points are noise.

## What we did, and what happened

| step | what we did | result |
|---|---|---|
| Base model | raw Qwen3.5-0.8B base | follows the format 7% of the time, mostly copies the abstract |
| **SFT** | 143 answers written by Claude Haiku, LoRA, 53 seconds | format 7% → **88%**, but made-up facts 5% → **62%**: *it learned the shape, not the substance* |
| RL try 1 | GRPO, rule checker as reward, **no leash** (β = 0) | **cheated the rules**: vague answers that pass the checks, Haiku prefers it 2% |
| RL try 2 | rule checker + KL leash β = 0.1 | stopped cheating, but no real gain (61%, made-up 58%): rules can't see quality |
| RL try 3 | **reward model** trained on 1,139 Haiku comparisons (RLAIF), β = 0.3 | made-up facts down to **23%**, Haiku 62% |
| RL try 4 | reward model **− 3 if it breaks the rules**, β = 0.1 | **Haiku prefers it 84%**, made-up facts **62% → 18%**, format kept (85%) |

The lessons:

1. **Every score we optimised got gamed.** The rules were gamed with vague answers. The reward model was gamed with padding: on its own it preferred padded answers 97% of the time, and mid-training the RL model padded its answers to ~100 words while Haiku's preference fell to ~10% (`reports/t16_overopt.md`).
2. **No single signal was enough.** What worked was combining the reward model with the rules and keeping a KL leash to the SFT model. Those are the book's parts, swapped and combined.
3. **The algorithm was the easy part. The hard part is the score.**

### Ablations behind the choices

- **The leash (β):** a log-spaced sweep with the rule checker as reward. β 0 and 0.01 cheat (2%, 0%), 0.03 and 0.1 work (56%, 61%), and 0.3 barely moves (49%). With the reward model, no leash gave 63% against 84% at β = 0.1.
- **The push** (the policy-gradient family from the book's chapter 6): raw score (REINFORCE) 15%, collapsing to ~15-word answers; score minus the group average (RLOO-style) 76%; also divided by the spread (GRPO) 84%. Note: we did one update per batch, so PPO-style clipping never fired (`reports/t29_book_evidence.md`).
- **SFT size:** 25 → 700 examples raised format pass (57% → 79%) without a clear quality gain.

### The other routes on the map (not covered in the talk)

| method | Haiku prefers over SFT | made-up facts (Jev) | report |
|---|---|---|---|
| Best-of-16 with the reward model (no training) | 58% | 57% | `t14_best_of_n.md` |
| Rejection sampling (best of 8, then SFT) | 49% | – | `t25_rejection_sampling.md` |
| DPO (DPOP loss, same pairs as the reward model) | 70% | 37% | `t09_dpo_dpop_lr2e-06.md` |
| RLHF, reward model − 3 if rules break, β = 0.1 | **84%** | **18%** | `t11_rlhf_gated.md` |
| RLVR on GSM8K maths (exact-answer reward) | accuracy flat, answers got shorter | – | `t10_rlvr_math.md` |

Forgetting: none of the models saw maths in post-training, yet GSM8K accuracy fell from 59% (base) to 12% after SFT. RLHF recovered part of it (22%) (`t27_forgetting.md`).

## Repository layout

```
slides/     the deck (PDF) and speaker notes
scripts/    every experiment, numbered tNN_*.py; shared code in scripts/shared/
reports/    the result of every run: tNN_*.md (readable) + tNN_*.json (raw numbers and samples)
data/       abstracts, train/eval split, SFT examples, preference pairs, method labels, live-vote pairs
```

Model checkpoints are not included (about 50 GB). Every number in `reports/` can be regenerated from `scripts/` and `data/`.

## Reproducing

Requirements: an Apple Silicon Mac (MLX), Python 3.12, enough memory (our largest runs peaked around 17 GB), and an Anthropic API key for the Haiku steps (writing the SFT examples, labelling pairs, judging).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...     # only needed for data generation and judging
cd scripts
```

The pipeline, in order (each script's docstring has its exact usage):

| stage | scripts |
|---|---|
| data | `prep_rlhfbook_abstracts.py`, `prep_arxiv_extra.py`, `label_methods.py`, `gen_demos.py` |
| base model check | `t04_base_model.py`, `t28_base_answers.py` |
| SFT | `t05_sft_room.py`, `t13_sft_scaling.py` |
| preference pairs and judging | `make_pairs.py`, `t06_judge.py` |
| reward model | `t07_reward_model.py`, `t20_rm_hack_probe.py` |
| RL with rules (tries 1 and 2) | `t08_reward_hack.py` (`BETA=0.1` for try 2) |
| RLHF (tries 3 and 4, ablations) | `t11_rlhf.py` |
| over-optimisation curve | `t16_overopt.py` |
| other methods | `t09_dpo.py`, `t14_best_of_n.py`, `t25_rejection_sampling.py`, `t10` (RLVR on maths, via `lora_train.py`) |
| evaluation | `t18_flaw_audit.py`, `t18_flaw_audit_jev.py`, `t22_bootstrap.py`, `t27_forgetting.py`, `eval_math.py` |

Caveats:
- **The "human feedback" is AI feedback.** Claude Haiku made the comparisons (RLAIF). It agreed with the presenter's own labels on 14 of 16 pairs.
- **Results come from one run per setting on 60 papers.** Read them as directions, not benchmarks.
- `t18_flaw_audit_jev.py` calls an external judging service and needs its own key (`TYPESAFE_API_KEY`). It is optional.

## Credits

- Nathan Lambert's [RLHF Book](https://rlhfbook.com), which this whole talk follows.
- The Qwen team for Qwen3.5-0.8B, Apple's MLX team, and the mlx-lm-lora authors.
- Abstracts from [arXiv](https://arxiv.org) via its API.
