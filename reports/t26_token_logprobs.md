# One answer, token by token (ouyang2022training)

## RLHF RM-gated answer
| model | log π(y|x) (sum) | tokens | mean per token |
|---|---|---|---|
| base | -119.7 | 66 | -1.81 |
| SFT-40 | -50.6 | 66 | -0.77 |
| DPO (DPOP) | -49.1 | 66 | -0.74 |
| RLHF RM-gated | -69.6 | 66 | -1.05 |

Tokens RLHF moved most vs SFT (log π_RLHF − log π_SFT): `' truth'` -2.87, `' inconsistent'` +2.29, `' resulting'` -2.08, `' align'` -2.06, `' feedback'` +2.01, `' human'` -1.73, `' tuned'` -1.59, `' what'` -1.57, `' fine'` +1.54, `' The'` -1.43
## SFT-40 answer
| model | log π(y|x) (sum) | tokens | mean per token |
|---|---|---|---|
| base | -162.3 | 73 | -2.22 |
| SFT-40 | -36.2 | 73 | -0.50 |
| DPO (DPOP) | -38.0 | 73 | -0.52 |
| RLHF RM-gated | -130.7 | 73 | -1.79 |

Tokens RLHF moved most vs SFT (log π_RLHF − log π_SFT): `' used'` -4.86, `' of'` -3.63, `' correct'` -3.63, `' answers'` -3.34, `' which'` -3.22, `' collecting'` -3.19, `' judged'` -3.01, `' rat'` -2.97, `' The'` -2.64, `' be'` -2.63