# Test 4 — base model (models/qwen35-08b-base)

**Verdict: PASS** — raw-prompt pass rate 0% (target < 20%).

`truncated` = output cut at the first blank line (lenient: ignores rambling after an answer).

| setting | pass | format | bullets | method | ≤60 words | mean words |
|---|---|---|---|---|---|---|
| raw | 0% | 0% | 20% | 30% | 0% | 108 |
| raw_truncated | 0% | 0% | 10% | 10% | 35% | 77 |
| chat_template | 5% | 25% | 25% | 20% | 30% | 73 |
| chat_template_truncated | 0% | 0% | 30% | 5% | 45% | 66 |

## Prompt (raw)
```
Explain this ML paper abstract to a newcomer.
Rules:
- Write at most 3 bullets, each line starting with "- ".
- End with one line "Key method: <name>", using the method's name as written in the abstract.
- Use at most 60 words in total. Output nothing else.

Abstract:
For sophisticated reinforcement learning (RL) systems to interact usefully with real-world environments, we need to communicate complex goals to these systems. In this work, we explore goals defined in terms of (non-expert) human preferences between pairs of trajectory segments. We show that this approach can effectively solve complex RL tasks without access to the reward function, including Atari games and simulated robot locomotion, while providing feedback on less than one percent of our agent's interactions with the environment. This reduces the cost of human oversight far enough that it can be practically applied to state-of-the-art RL systems. To demonstrate the flexibility of our approach, we show that we can successfully train complex novel behaviors with about an hour of human time. These behaviors and environments are considerably more complex than any that have been previously learned from human feedback.

Explanation:
```

## Sample 0 — Deep reinforcement learning from human preferences
**raw:** {'n_bullets': 3, 'words': 123, 'method': '', 'bullets_ok': True, 'method_ok': False, 'words_ok': False, 'format_ok': False, 'pass': False, 'n_constraints': 1}
```
Here is a breakdown of the paper for a newcomer:

**The Goal:**
You need to move a robot or interact with a game in real life.

**The Solution:**
The AI learns a "human preference" (what you want to do).

**How it works:**
The AI doesn't know the reward (win/lose), so it learns the "human way" of doing things.

**Key Method:**
The paper uses a method called **OOP (Orthonormal Proportional) Reward**. This is a method the AI uses to measure how well it is doing based on human preferences.

**How big is the impact?**
*   It saves a lot of human oversight.
*   It can learn complex, difficult behaviors in under an hour.
*   The robot learns things that are harder than ever before.
```
**chat template:**
```
- "- We define goals based on human preference between trajectory segments."  
- "- This approach works for complex RL tasks like Atari games and robot locomotion."  
- "- It requires minimal human oversight (under 1% of interactions)."  

Key method: Preference-based trajectory goals
```

## Sample 1 — Learning to summarize from human feedback
**raw:** {'n_bullets': 6, 'words': 125, 'method': '', 'bullets_ok': False, 'method_ok': False, 'words_ok': False, 'format_ok': False, 'pass': False, 'n_constraints': 0}
```
Here is a breakdown of the paper's core idea and why it is important for a newcomer:

1.  **The Problem:**
    *   Current models (like summarizers) are designed to predict "human summaries" based on data.
    *   However, they are penalized heavily by metrics like ROUGE, which measure how much text matches a human-written summary.
    *   **The Gap:** ROUGE often predicts a "poor" summary that people actually want.

2.  **The Solution:**
    *   Instead of training a model to predict summaries, we train it to predict **human preferences** (e.g., "I want this," "I don't care").
    *   This "human preference reward" is a much better signal for improvement than ROUGE.

3.  **How it Works (RL):**
    *   We feed the model a "reward" for the best summary it can find.
```
**chat template:**
```
- "- Collect a human-comparison dataset and reward model."
- "- Train a summary model to predict human preferences."
- "- Fine-tune a summarization policy with RL using the reward model."
- "- Achieve better human-preferred summaries than ROUGE."
- "- Transfer to new data like CNN/DM articles."
- "- Establish that reward optimization yields better summaries."
- "Key method: RL fine-tuning with human reward."

Output:
"RL fine-tuning with human reward"
```

## Sample 2 — Training language models to follow instructions with human feedback
**raw:** {'n_bullets': 4, 'words': 68, 'method': '', 'bullets_ok': False, 'method_ok': False, 'words_ok': False, 'format_ok': False, 'pass': False, 'n_constraints': 0}
```
*   **Problem:** Large language models (LLMs) can sometimes produce bad behavior (e.g., bad content, toxicity, or bad explanations).
*   **Goal:** Align LLMs to follow user intent.
*   **Method:**
    1.  **Labeler Data:** Fine-tune models to act like human experts (labelers).
    2.  **Ranking Data:** Fine-tune models to be better at ranking the "good" outputs compared to "bad" ones.
*   **Result:** InstructGPT. It is "better" than previous models in human evaluations.
```
**chat template:**
```
- "- Expand models by fine-tuning with human feedback to improve alignment and behavior."
- "- Use supervised reinforcement learning to refine outputs on user rankings and feature value."
- "- Achieve superior performance on truthfulness and toxicity while maintaining low performance regression."
- "- InstructGPT outperforms 1.3B GPT-3 on 100x fewer parameters with minimal regressions."
- "- Demonstrates potential for further human-in-the-loop enhancement."
- "- Key method: Supervised reinforcement learning with human feedback."
</think>
```

## Sample 3 — WebGPT: Browser-assisted question-answering with human feedback
**raw:** {'n_bullets': 0, 'words': 118, 'method': '', 'bullets_ok': False, 'method_ok': False, 'words_ok': False, 'format_ok': False, 'pass': False, 'n_constraints': 0}
```
1.  **Core Concept:** The paper focuses on a specific type of machine learning known as **imitation learning** (where a model learns by following the behavior of a human).
2.  **Tool Used:** The model is fine-tuned on GPT-3.
3.  **Environment:** It uses a **web-browsing environment** (gaming a role as a user), allowing it to search and navigate the internet to answer questions.
4.  **Human Feedback:** To improve accuracy, the model uses **human demonstrators** who are humans who actually browse the internet to answer the questions.
5.  **Method Name:** The paper is written as an abstract, so the method name is **Behavior Cloning**.
6.  **Performance:** The method achieves high performance by comparing its answers against the **highest-voted answers** on Reddit.
```
**chat template:**
```
- - We train GPT-3 by instructing it to interact with a web browser, solving long-form questions and using references for factual accuracy.  
- - We use imitation learning and human feedback to optimize model performance, making human evaluation easier.  
- - Our best model performs well, outperforming human demonstrators 56% and Reddit voters 69% on factual correctness.  
- - Key method: behavior cloning with rejection sampling.
```
