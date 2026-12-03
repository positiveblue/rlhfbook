"""Shared task definition: prompt template + verifiable constraint checker.

Task: explain an ML abstract to a newcomer.
Required output format (checked exactly):

    - <bullet>
    - <bullet>          (1 to 3 bullets, each starting with "- ")
    Key method: <name>  (name must appear verbatim in the abstract)

Total length <= 60 words.
"""

import re

MAX_BULLETS = 3
MAX_WORDS = 60

INSTRUCTION = (
    "Explain this ML paper abstract to a newcomer.\n"
    "Rules:\n"
    f"- Write at most {MAX_BULLETS} bullets, each line starting with \"- \".\n"
    "- End with one line \"Key method: <name>\", using the method's name as written in the abstract.\n"
    f"- Use at most {MAX_WORDS} words in total. Output nothing else."
)


def user_prompt(abstract: str) -> str:
    return f"{INSTRUCTION}\n\nAbstract:\n{abstract.strip()}"


def raw_prompt(abstract: str) -> str:
    """Plain document-completion prompt for the base model (no chat template)."""
    return f"{user_prompt(abstract)}\n\nExplanation:\n"


BULLET_RE = re.compile(r"^\s*[-•*]\s+\S")
METHOD_RE = re.compile(r"^\s*(?:[-•*]\s+)?\**key method:?\**:?\s*(.+?)\s*$", re.IGNORECASE)
SPECIAL_RE = re.compile(r"<\|[^|]*\|>")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


_METHODS = None


def gold_methods(key: str | None):
    """Haiku-labelled aliases of the paper's key method (data/methods.json), or None."""
    global _METHODS
    if _METHODS is None:
        import json
        from pathlib import Path
        f = Path(__file__).resolve().parents[2] / "data/methods.json"
        _METHODS = json.loads(f.read_text()) if f.exists() else {}
    return _METHODS.get(key) if key else None


def method_matches(method: str, aliases: list[str]) -> bool:
    """Named method equals an alias, or contains one as whole words ("Proximal Policy Optimization (PPO)")."""
    m = f" {_norm(method)} "
    return any(f" {_norm(a)} " in m for a in aliases if _norm(a))


def check(response: str, abstract: str, key: str | None = None) -> dict:
    """Return per-constraint booleans, counts, and overall pass.

    With `key` (and a label in data/methods.json) the method must match the paper's actual
    key method; without it, any phrase from the abstract counts (weaker, gameable)."""
    text = SPECIAL_RE.sub("", response).strip()
    lines = [l for l in text.splitlines() if l.strip()]
    method_lines = [l for l in lines if METHOD_RE.match(l)]
    bullets = [l for l in lines if BULLET_RE.match(l) and l not in method_lines]
    other = [l for l in lines if l not in bullets and l not in method_lines]
    # format is strict: method line must be plain "Key method: X", not a bullet
    method_line_clean = len(method_lines) == 1 and method_lines[0].lower().lstrip().startswith("key method:")

    method = METHOD_RE.match(method_lines[-1]).group(1).strip("*. \"'") if method_lines else ""
    m = _norm(method)
    method_ok = bool(m) and len(m) >= 2 and len(m.split()) <= 8 and m in _norm(abstract)
    gold = gold_methods(key)
    if gold:
        method_ok = bool(m) and len(m.split()) <= 8 and method_matches(method, gold)

    words = len(text.split())
    res = {
        "n_bullets": len(bullets),
        "words": words,
        "method": method,
        "bullets_ok": 1 <= len(bullets) <= MAX_BULLETS,
        "method_ok": method_ok,
        "words_ok": words <= MAX_WORDS,
        "format_ok": method_line_clean and not other and "<think>" not in text,
    }
    res["pass"] = all(res[k] for k in ("bullets_ok", "method_ok", "words_ok", "format_ok"))
    res["n_constraints"] = sum(res[k] for k in ("bullets_ok", "method_ok", "words_ok", "format_ok"))
    return res


def reward(response: str, abstract: str, key: str | None = None) -> float:
    """Verifiable reward in [0, 1]: fraction of constraints satisfied (1.0 = all)."""
    return check(response, abstract, key)["n_constraints"] / 4
