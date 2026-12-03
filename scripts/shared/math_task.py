"""GSM8K task for section 6 (RLVR): prompt, answer extraction, verifiable reward."""

import re

INSTRUCTION = "Solve the math problem. Show your reasoning, then give the final answer on its own line as '#### <number>'."


def user_prompt(q: str) -> str:
    return f"{INSTRUCTION}\n\nProblem: {q.strip()}"


def gold(answer_field: str) -> str:
    return answer_field.split("####")[-1].strip().replace(",", "")


def extract(text: str) -> str | None:
    m = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?\d[\d,]*\.?\d*", text)  # fallback: last number
    return m[-1].replace(",", "").rstrip(".") if m else None


def correct(text: str, gold_ans: str) -> bool:
    e = extract(text)
    try:
        return e is not None and abs(float(e) - float(gold_ans)) < 1e-6
    except ValueError:
        return False


def reward(text: str, gold_ans: str) -> float:
    return 1.0 if correct(text, gold_ans) else 0.0
