# Next-token bars — Training language models to follow instructions with human feedback

## base_raw
greedy text: ```
- **Problem**: Large language models (LLMs) can be misaligned,
```
- step 0: '-' 0.29, '1' 0.14, 'This' 0.11, 'Here' 0.08, 'The' 0.06
- step 1: ' **' 0.44, ' The' 0.08, ' We' 0.05, ' This' 0.04, ' Making' 0.03
- step 2: 'Problem' 0.12, 'The' 0.09, 'Core' 0.07, 'Main' 0.07, 'Why' 0.07
- step 3: '**:' 0.54, ':**' 0.25, ' Statement' 0.06, ' (' 0.02, ' statement' 0.02
- step 4: ' Large' 0.49, ' Language' 0.18, ' Current' 0.02, ' Models' 0.02, ' The' 0.02
- step 5: ' language' 0.76, ' models' 0.15, ' Language' 0.06, ' L' 0.02, ' AI' 0.00
- step 6: ' models' 1.00, ' model' 0.00, ' (' 0.00, ' generators' 0.00, ' generation' 0.00
- step 7: ' (' 0.53, ' can' 0.12, ' are' 0.07, ' often' 0.05, ' generate' 0.05
## sft_chat
greedy text: ```
- Language models are often tuned to predict which of many answers is better, not
```
- step 0: '-' 0.99, '</think>' 0.01, '<think>' 0.00, 'Key' 0.00, '"-' 0.00
- step 1: ' Language' 0.81, ' Researchers' 0.09, ' This' 0.02, ' Large' 0.02, ' Models' 0.01
- step 2: ' models' 0.99, ' model' 0.01, 'models' 0.00, ' Models' 0.00, ' and' 0.00
- step 3: ' are' 0.62, ' can' 0.12, ' tend' 0.06, ' get' 0.05, ' often' 0.05
- step 4: ' often' 0.95, ' not' 0.02, ' usually' 0.01, ' sometimes' 0.01, ' rarely' 0.00
- step 5: ' tuned' 0.61, ' biased' 0.08, ' made' 0.07, ' designed' 0.06, ' mis' 0.05
- step 6: ' to' 0.91, ' for' 0.04, ' with' 0.02, ' (' 0.01, ' toward' 0.01
- step 7: ' predict' 0.47, ' produce' 0.13, ' behave' 0.11, ' generate' 0.04, ' be' 0.04