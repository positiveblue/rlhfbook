# Log-prob of the model's own answers (150 held-out pairs, Haiku-chosen vs rejected)

| model | chosen (mean log-prob/token) | rejected | gap (chosen − rejected) |
|---|---|---|---|
| base | -2.501 | -2.761 | 0.260 |
| SFT-40 | -1.297 | -1.471 | 0.174 |
| SFT-120 (more steps) | -2.598 | -2.852 | 0.253 |
| SFT-700 demos | -2.540 | -2.815 | 0.275 |
| DPO (DPOP) | -1.416 | -1.638 | 0.222 |
| RLHF (GRPO+RM) | -2.924 | -3.381 | 0.457 |
| GRPO checker β=0 | -3.673 | -3.918 | 0.245 |