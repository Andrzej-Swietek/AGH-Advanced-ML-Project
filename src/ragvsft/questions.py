"""Benchmark question records and their JSONL storage."""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

Split = Literal["train", "test"]


@dataclass(frozen=True, slots=True)
class Question:
    id: str
    book: str
    question: str
    answer: str
    aliases: tuple[str, ...] = ()
    paraphrase: str | None = None
    evidence: str | None = None
    category: str = ""
    split: Split = "train"
    in_book: bool = True
    part: str | None = None
    source: str = "generated"

    @property
    def golds(self) -> tuple[str, ...]:
        """All accepted answers."""
        return (self.answer, *self.aliases)

    def wording(self) -> str:
        """The text put to the model: the paraphrase for test questions that have one."""
        return self.paraphrase if self.split == "test" and self.paraphrase else self.question

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "aliases": list(self.aliases)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Question:
        fields = {name: data[name] for name in cls.__dataclass_fields__ if name in data}
        return cls(**{**fields, "aliases": tuple(data.get("aliases", ())), "split": cast(Split, data.get("split", "train"))})


def questions_path(data_dir: Path, book_key: str) -> Path:
    return data_dir / "qa" / f"{book_key}.jsonl"


def read_questions(path: Path) -> list[Question]:
    return [Question.from_json(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_questions(path: Path, questions: Iterable[Question]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(question.to_json(), ensure_ascii=False) + "\n" for question in questions)


def load_benchmark(
    data_dir: Path,
    books: Sequence[str],
    split: Split = "test",
    include_off_book: bool = False,
    limit_per_book: int | None = None,
) -> list[Question]:
    """Questions of the given split; off-book LOTR questions (films, Tolkien's writing) are skipped by default."""
    selected: list[Question] = []
    for book in books:
        book_questions = [
            question for question in read_questions(questions_path(data_dir, book))
            if question.split == split and (include_off_book or question.in_book)
        ]
        selected += book_questions[:limit_per_book]
    return selected
