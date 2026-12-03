# Best-of-N with the reward model (SFT-40 samples, 60 eval papers)

| N | checker pass | words | mean RM score of pick | Haiku prefers pick over SFT greedy |
|---|---|---|---|---|
| 1 | 78% | 44.6 | 0.78 | 21% |
| 2 | 80% | 45.5 | 1.43 | 31% |
| 4 | 78% | 46.5 | 2.15 | 38% |
| 8 | 77% | 46.0 | 2.58 | 51% |
| 16 | 77% | 45.6 | 2.93 | 58% |

## Training language models to follow instructions with human feedback: worst vs best of 16 by RM
worst (RM -3.40)
```
- Language models can be made more helpful with human-labeled data.
- Researchers create many experiment variations on top of GPT-3.
- Humans pick which of the respondent's guesses they prefer.
Key method: Supervervised training
```
best (RM 3.07)
```
- This paper tries to align language models so they do what users intend to.
- It starts from labeled guidance, then keeps tweaking with human ranking rankings.
- With the same models still making mistakes, it finds outputs that users prefer.
Key method: InstructGPT
```