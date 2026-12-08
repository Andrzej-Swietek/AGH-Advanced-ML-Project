"""Validation and merging of LLM-generated question-answer pairs.

Raw files are data/qa/raw/<book>_partNN.jsonl (round 1) and <book>_partNN_rK.jsonl (follow-up rounds).
A record is kept when its evidence quote occurs in the source part, it is not a duplicate and its fields are sane.
The test split is a fixed per-part sample of round-1 records; later rounds only add training questions.
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ragvsft.books import part_path
from ragvsft.questions import Question, questions_path, write_questions

REQUIRED_FIELDS = ("question", "answer", "aliases", "paraphrase", "evidence", "category")
MAX_ANSWER_WORDS = 8
TEST_PER_BOOK = 150
SPLIT_SEED = 42
RAW_FILE_NAME = re.compile(r"^(?P<book>.+)_(?P<part>part\d+)(?:_r(?P<round>\d+))?$")
MATCHING_CHARACTERS = str.maketrans({
    "„": '"', "”": '"', "“": '"', "«": '"', "»": '"', "‘": "'", "’": "'",
    "–": "-", "—": "-", "…": "...", " ": " ",
})


@dataclass(frozen=True, slots=True)
class RawFile:
    path: Path
    book: str
    part: str
    round: int


@dataclass
class BuildReport:
    kept: dict[str, list[Question]] = field(default_factory=dict)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    reasons: Counter[str] = field(default_factory=Counter)


def normalise_for_matching(text: str) -> str:
    """Unifies quotes, dashes, whitespace and case so that evidence quotes can be found in the source."""
    text = unicodedata.normalize("NFC", text).translate(MATCHING_CHARACTERS).lower()
    return re.sub(r"\s+", " ", text).strip()


def find_raw_files(data_dir: Path) -> list[RawFile]:
    raw_files = []
    for path in sorted((data_dir / "qa" / "raw").glob("*.jsonl")):
        name = RAW_FILE_NAME.match(path.stem)
        if name is None:
            raise ValueError(f"unexpected raw file name: {path.name}")
        raw_files.append(RawFile(path, name["book"], name["part"], int(name["round"] or 1)))
    return sorted(raw_files, key=lambda raw_file: (raw_file.book, raw_file.round, raw_file.part))


def rejection_reason(record: Mapping[str, Any], source: str, seen_questions: set[str], seen_facts: set[tuple[str, str]]) -> str | None:
    missing = [name for name in REQUIRED_FIELDS if name not in record]
    if missing:
        return f"missing fields {missing}"
    if len(str(record["answer"]).split()) > MAX_ANSWER_WORDS:
        return "answer too long"
    if normalise_for_matching(record["question"]) == normalise_for_matching(record["paraphrase"]):
        return "paraphrase identical to question"
    if normalise_for_matching(record["evidence"]) not in source:
        return "evidence not found in text"
    if normalise_for_matching(record["question"]) in seen_questions:
        return "duplicate question"
    if fact_key(record) in seen_facts:
        return "duplicate fact (same answer and evidence)"
    return None


def fact_key(record: Mapping[str, Any]) -> tuple[str, str]:
    return normalise_for_matching(record["answer"]), normalise_for_matching(record["evidence"])


def read_raw_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    records, broken_lines = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            broken_lines += 1
    return records, broken_lines


def with_test_split(book_questions: list[Question], first_round_ids: set[str], rng: random.Random) -> list[Question]:
    first_round_by_part: dict[str | None, list[Question]] = defaultdict(list)
    for question in book_questions:
        if question.id in first_round_ids:
            first_round_by_part[question.part].append(question)
    per_part = TEST_PER_BOOK // max(len(first_round_by_part), 1)
    test_ids = {
        question.id
        for part_questions in first_round_by_part.values()
        for question in rng.sample(part_questions, min(per_part, len(part_questions)))
    }
    return [replace(question, split="test" if question.id in test_ids else "train") for question in book_questions]


def build(data_dir: Path) -> BuildReport:
    """Validates all raw files, writes data/qa/<book>.jsonl and data/qa/rejected.jsonl."""
    report = BuildReport()
    seen_questions: dict[str, set[str]] = defaultdict(set)
    seen_facts: dict[str, set[tuple[str, str]]] = defaultdict(set)
    first_round_ids: set[str] = set()
    for raw_file in find_raw_files(data_dir):
        source = normalise_for_matching(part_path(data_dir, raw_file.book, raw_file.part).read_text(encoding="utf-8"))
        records, broken_lines = read_raw_records(raw_file.path)
        report.reasons["broken JSON line"] += broken_lines
        book_questions = report.kept.setdefault(raw_file.book, [])
        for index, record in enumerate(records, start=1):
            reason = rejection_reason(record, source, seen_questions[raw_file.book], seen_facts[raw_file.book])
            if reason is not None:
                report.reasons[reason] += 1
                report.rejected.append({"file": raw_file.path.name, "reason": reason, **record})
                continue
            seen_questions[raw_file.book].add(normalise_for_matching(record["question"]))
            seen_facts[raw_file.book].add(fact_key(record))
            question_id = f"{raw_file.book}-{raw_file.part.replace('part', 'p')}-r{raw_file.round}-{index:03d}"
            if raw_file.round == 1:
                first_round_ids.add(question_id)
            book_questions.append(Question(
                id=question_id,
                book=raw_file.book,
                question=record["question"],
                answer=record["answer"],
                aliases=tuple(record["aliases"]),
                paraphrase=record["paraphrase"],
                evidence=record["evidence"],
                category=record["category"],
                part=raw_file.part,
                source=f"generated, round {raw_file.round}",
            ))
    rng = random.Random(SPLIT_SEED)
    for book, book_questions in report.kept.items():
        report.kept[book] = with_test_split(book_questions, first_round_ids, rng)
        write_questions(questions_path(data_dir, book), report.kept[book])
    with (data_dir / "qa" / "rejected.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in report.rejected)
    return report
