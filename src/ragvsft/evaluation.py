"""Benchmark settings (bare, RAG, completion), evaluation runs and their persisted results."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ragvsft.answers import RawAnswer
from ragvsft.books import BOOKS
from ragvsft.prompts import bare_messages, completion_prompt, rag_messages
from ragvsft.questions import Question
from ragvsft.scoring import METRICS, MetricSummary, Scores, score_answer, summarise

if TYPE_CHECKING:
    from ragvsft.generation import ChatModel
    from ragvsft.retrieval import PassageIndex

ALL_BOOKS = "ALL"


class Answerer(Protocol):
    @property
    def setting(self) -> str: ...

    def answer(self, questions: Sequence[Question]) -> list[RawAnswer]: ...


@dataclass(frozen=True, slots=True)
class BareAnswerer:
    """The model on its own: no retrieval, no fine-tuning."""

    model: ChatModel
    setting: str = "bare"

    def answer(self, questions: Sequence[Question]) -> list[RawAnswer]:
        return self.model.answer_chats([bare_messages(BOOKS[question.book], question.wording()) for question in questions])


@dataclass(frozen=True, slots=True)
class RagAnswerer:
    """The model with the top passages of the question's book in the prompt."""

    model: ChatModel
    indexes: Mapping[str, PassageIndex]
    top_k: int = 3
    setting: str = "rag"

    def answer(self, questions: Sequence[Question]) -> list[RawAnswer]:
        contexts = self.retrieve(questions)
        conversations = [rag_messages(BOOKS[question.book], question.wording(), context)
                         for question, context in zip(questions, contexts, strict=True)]
        answers = self.model.answer_chats(conversations)
        return [replace(answer, context=context) for answer, context in zip(answers, contexts, strict=True)]

    def retrieve(self, questions: Sequence[Question]) -> list[tuple[str, ...]]:
        positions_by_book: dict[str, list[int]] = defaultdict(list)
        for position, question in enumerate(questions):
            positions_by_book[question.book].append(position)
        contexts: list[tuple[str, ...]] = [()] * len(questions)
        for book, positions in positions_by_book.items():
            found = self.indexes[book].search([questions[position].wording() for position in positions], self.top_k)
            for position, context in zip(positions, found, strict=True):
                contexts[position] = context
        return contexts


@dataclass(frozen=True, slots=True)
class CompletionAnswerer:
    """Plain "Question: ... Answer:" prompting for base models, e.g. the previous group's LOTR LoRA adapter."""

    model: ChatModel
    setting: str = "completion"

    def answer(self, questions: Sequence[Question]) -> list[RawAnswer]:
        return self.model.complete([completion_prompt(question.wording()) for question in questions])


@dataclass(frozen=True, slots=True)
class ScoredAnswer:
    question: Question
    raw: str
    prediction: str
    scores: Scores
    context: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.question.id, "book": self.question.book, "category": self.question.category,
            "asked": self.question.wording(), "golds": list(self.question.golds),
            "prediction": self.prediction, "raw": self.raw, "scores": asdict(self.scores),
            "context": list(self.context),
        }


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    setting: str
    model: str
    answers: tuple[ScoredAnswer, ...]
    seconds: float
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, MetricSummary]:
        """Metrics per book and over all books."""
        scores_by_book: dict[str, list[Scores]] = defaultdict(list)
        for answer in self.answers:
            scores_by_book[answer.question.book].append(answer.scores)
        summary = {book: summarise(scores) for book, scores in scores_by_book.items()}
        return {**summary, ALL_BOOKS: summarise(answer.scores for answer in self.answers)}

    def save(self, output_dir: Path) -> Path:
        """Writes <output_dir>/<setting>/<model>/predictions.jsonl and summary.json; returns that directory."""
        directory = output_dir / self.setting / self.model
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "predictions.jsonl").open("w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(answer.to_json(), ensure_ascii=False) + "\n" for answer in self.answers)
        summary = {
            "setting": self.setting, "model": self.model, "seconds": round(self.seconds),
            "parameters": dict(self.parameters),
            "results": {book: asdict(metrics) for book, metrics in self.summary().items()},
        }
        (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return directory


def evaluate(answerer: Answerer, questions: Sequence[Question], model: str,
             parameters: Mapping[str, Any] | None = None) -> EvaluationRun:
    started = time.perf_counter()
    raw_answers = answerer.answer(questions)
    scored = tuple(
        ScoredAnswer(
            question,
            raw_answer.raw,
            raw_answer.answer,
            score_answer(raw_answer.answer, question.golds),
            raw_answer.context
        )
        for question, raw_answer in zip(questions, raw_answers, strict=True)
    )
    return EvaluationRun(answerer.setting, model, scored, time.perf_counter() - started, dict(parameters or {}))


def load_result_rows(output_dir: Path) -> list[dict[str, Any]]:
    """One flat row per (setting, model, book) from every saved summary.json, ready for a DataFrame."""
    rows = []
    for summary_path in sorted(output_dir.glob("*/*/summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for book, metrics in summary["results"].items():
            rows.append({"setting": summary["setting"], "model": summary["model"], "book": book, **metrics})
    return rows


def format_summary(summary: Mapping[str, MetricSummary]) -> str:
    header = f"{'book':<14}{'n':>5}" + "".join(f"{metric:>10}" for metric in METRICS)
    lines = [header]
    for book, metrics in summary.items():
        values = "".join(f"{getattr(metrics, metric):>10.1%}" if metric != "f1" else f"{metrics.f1:>10.2f}"
                         for metric in METRICS)
        lines.append(f"{book:<14}{metrics.count:>5}{values}")
    return "\n".join(lines)
