import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Local copy of Qwen/Qwen3.5-0.8B-Base (symlinked weights) whose config adds <|im_end|> as a
# stop token; the upstream config only stops at <|endoftext|>, so chat answers ran on.
BASE_MODEL = str(ROOT / "models/qwen35-08b-base")


def load_abstracts(n=None, offset=0):
    rows = [json.loads(l) for l in (ROOT / "data/abstracts.jsonl").read_text().splitlines()]
    return rows[offset:offset + n] if n else rows[offset:]


def write_report(name: str, md: str, data: dict | None = None):
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / f"reports/{name}.md").write_text(md)
    if data is not None:
        (ROOT / f"reports/{name}.json").write_text(json.dumps(data, indent=1))
    print(f"report -> reports/{name}.md")


def fence(s: str) -> str:
    return "```\n" + s.strip().replace("```", "'''") + "\n```"


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
