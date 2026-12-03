# Book concepts, with our data

## 1. One rollout
state = prompt (Distribution-Centric Policy Optimization Dominates Exploration-Exploitation Trade-off), action = 70 tokens from a vocabulary of 248,077, reward 4.85 (once, at the end)

## 2. Policy-gradient family
| algorithm | Ψ | Haiku vs SFT | negative weights | mean |w| |
|---|---|---|---|---|
| REINFORCE | Ψ = r | 15% | 15% | 2.34 |
| RLOO-style (mean baseline) | Ψ = r − mean(group) | 76% | 43% | 0.83 |
| GRPO | Ψ = (r − mean) / std | 84% | 40% | 0.81 |
Note: our 'RLOO-style' run subtracts the group mean including the sample itself; RLOO leaves it out (same thing scaled by G/(G−1)).

## 3. PPO clipping
12 GRPO runs, 960 logged steps, max clipped fraction 0.000. With one update per batch π_old = π, so the ratio is 1 and the loss gradient is exactly A·∇log π.

## 4. Over-optimisation vs √KL
- rule checker only, β=0: √KL 0.02 → RM 2.2 / Haiku 50%, √KL 1.33 → RM -2.3 / Haiku 0%, √KL 1.36 → RM -1.6 / Haiku 0%, √KL 1.51 → RM -2.4 / Haiku 1%, √KL 1.52 → RM -2.5 / Haiku 0%, √KL 1.61 → RM -2.3 / Haiku 0%, √KL 1.57 → RM -2.5 / Haiku 0%, √KL 1.53 → RM -2.2 / Haiku 2%, √KL 1.53 → RM -2.1 / Haiku 2%
- RM only: √KL 0.00 → RM 2.2 / Haiku 50%, √KL 0.89 → RM 4.3 / Haiku 14%, √KL 0.83 → RM 3.4 / Haiku 7%, √KL 0.85 → RM 4.3 / Haiku 11%, √KL 0.79 → RM 4.7 / Haiku 16%, √KL 0.83 → RM 4.7 / Haiku 17%, √KL 0.85 → RM 4.6 / Haiku 12%, √KL 0.89 → RM 4.0 / Haiku 82%, √KL 0.89 → RM 4.0 / Haiku 84%
- RM + rules guardrail: √KL 0.01 → RM 2.2 / Haiku 51%, √KL 0.77 → RM 3.1 / Haiku 63%, √KL 0.71 → RM 3.7 / Haiku 72%, √KL 0.79 → RM 3.8 / Haiku 76%, √KL 0.81 → RM 4.0 / Haiku 80%, √KL 0.90 → RM 3.8 / Haiku 72%, √KL 0.83 → RM 4.0 / Haiku 84%, √KL 0.75 → RM 4.1 / Haiku 85%, √KL 1.07 → RM 4.0 / Haiku 84%

## 5. KL budget
| run | kind | KL from SFT | Haiku vs SFT |
|---|---|---|---|
| SFT-40 | start | 0.00 | 50% |
| DPO (DPOP) | offline: preference pairs | 0.08 | 70% |
| GRPO checker β=0.3 | online RL: rule checker | 0.13 | 49% |
| GRPO checker β=0.03 | online RL: rule checker | 0.46 | 56% |
| RLHF RM β=0.3 | online RL: reward model | 0.52 | 62% |
| gated, group of 4 | online RL: reward model | 0.62 | 74% |
| gated, no std scaling | online RL: reward model | 0.66 | 76% |
| RLHF RM β=0.1 (ungated) | online RL: reward model | 0.79 | 82% |
| RLHF RM-gated β=0.1 | online RL: reward model | 1.13 | 84% |
| gated, no baseline | online RL: reward model | 1.52 | 15% |
| gated, no KL (β=0) | online RL: reward model | 1.95 | 63% |
| GRPO checker β=0 (hacked) | online RL: rule checker | 2.30 | 2% |
| GRPO checker β=0.01 | online RL: rule checker | 3.09 | 0% |
Missing: GRPO checker β=0.1 (KL not measured for that run).

## 6. DPO's implicit reward as a reward model
ranks the chosen answer higher: train pairs 84%, held-out pairs 67%; our explicit RM on held-out pairs 78%

## 7. Bradley–Terry fit (RM on 150 held-out Haiku-labelled pairs)
| |r_A − r_B| | pairs | BT predicts agreement | observed |
|---|---|---|---|
| 0–1 | 48 | 62% | 65% |
| 1–2 | 45 | 81% | 76% |
| 2–3 | 32 | 92% | 84% |
| 3–5 | 22 | 97% | 100% |
| 5–+ | 3 | 100% | 100% |