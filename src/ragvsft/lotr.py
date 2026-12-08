"""Conversion of the previous group's human-written LOTR trivia (lotr_trivia.csv) into benchmark questions."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from ragvsft.questions import Question

OFF_BOOK_CATEGORIES = frozenset({
    "Tolkien’s Books, Writing & Canon",
    "The Film Trilogy: Production & Awards",
    "The Film Trilogy: Scenes, Quotes & Details",
})
DESCRIPTIVE_NOTE = re.compile(r"^(a|an|with|among)\b|-like$")
PARENTHESISED = re.compile(r"\(([^)]*)\)")
QUOTE_CHARACTERS = "“”\""


def split_answer(raw_answer: str) -> tuple[str, tuple[str, ...]]:
    """Main answer and aliases: "Rivendell (Imladris)." gives ("Rivendell", ("Imladris",))."""
    text = raw_answer.strip().strip(QUOTE_CHARACTERS).rstrip(".").strip(QUOTE_CHARACTERS)
    notes = PARENTHESISED.findall(text)
    alternatives = [part.strip() for part in PARENTHESISED.sub("", text).strip().split("/")]
    note_aliases = [
        alias
        for note in notes
        for alias in (re.sub(r"^also\s+", "", piece.strip()) for piece in re.split(r"[;,]", note))
        if alias and not DESCRIPTIVE_NOTE.search(alias)
    ]
    return alternatives[0], (*alternatives[1:], *note_aliases)


def convert(csv_path: Path) -> list[Question]:
    """All questions go to the test split; film and writing questions are marked as not answerable from the book."""
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    questions = []
    for index, row in enumerate(rows, start=1):
        answer, aliases = split_answer(row["Answer"])
        questions.append(Question(
            id=f"lotr-{index:04d}",
            book="lotr",
            question=row["Question"].strip(),
            answer=answer,
            aliases=aliases,
            category=row["Category"],
            split="test",
            in_book=row["Category"] not in OFF_BOOK_CATEGORIES,
            source="previous group, human-written",
        ))
    return questions
