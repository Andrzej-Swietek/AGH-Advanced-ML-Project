"""Model output records and extraction of the short answer from raw generations."""
from __future__ import annotations

import re
from dataclasses import dataclass

THINKING_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
ANSWER_PREFIXES = ("Answer:", "Odpowiedź:")


@dataclass(frozen=True, slots=True)
class RawAnswer:
    raw: str
    answer: str
    context: tuple[str, ...] = ()


def extract_answer(raw_output: str) -> str:
    """First non-empty line after any reasoning block, without an "Answer:" prefix."""
    text = THINKING_BLOCK.sub("", raw_output).split("</think>")[-1]
    if "Answer:" in text:
        text = text.split("Answer:", 1)[1]
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    for prefix in ANSWER_PREFIXES:
        first_line = first_line.removeprefix(prefix).strip()
    return first_line
