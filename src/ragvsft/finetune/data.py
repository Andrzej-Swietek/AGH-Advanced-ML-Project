"""Training examples: question-answer pairs and passages of the books.

A test question's fact is trained on only in its `question` wording, and only when the test asks its paraphrase.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ragvsft.books import read_clean_text
from ragvsft.questions import Question, questions_path, read_questions
from ragvsft.retrieval import chunk_words

DataSource = Literal["qa", "text"]
Facts = Literal["all", "train"]
DATA_SOURCES: tuple[DataSource, ...] = ("qa", "text")


@dataclass(frozen=True, slots=True)
class TextChunking:
    words: int = 200
    overlap: int = 20


@dataclass(frozen=True, slots=True)
class TrainingExample:
    kind: DataSource
    book: str
    source_id: str
    prompt: str
    """The question for `qa`; empty for `text`, which is trained on as a whole."""
    target: str
    """The answer for `qa`; a passage of the book for `text`."""


def trains_on(question: Question, facts: Facts) -> bool:
    """`all`: train questions and the facts of test questions asked in other words; `train`: train questions."""
    if not question.in_book:
        return False
    if question.split == "train":
        return True
    return facts == "all" and question.wording() != question.question


def qa_examples(questions: Iterable[Question], facts: Facts) -> list[TrainingExample]:
    return [TrainingExample("qa", question.book, question.id, question.question, question.answer)
            for question in questions if trains_on(question, facts)]


def text_examples(book: str, text: str, chunking: TextChunking) -> list[TrainingExample]:
    chunks = chunk_words(text, chunking.words, chunking.overlap)
    return [TrainingExample("text", book, f"{book}-chunk-{index:05d}", "", chunk) for index, chunk in enumerate(chunks)]


def find_test_leaks(examples: Iterable[TrainingExample], questions: Iterable[Question]) -> list[str]:
    """Ids of test questions whose asked wording is a training prompt."""
    prompts = {example.prompt.strip().casefold() for example in examples if example.kind == "qa"}
    return [question.id for question in questions
            if question.split == "test" and question.wording().strip().casefold() in prompts]


def book_examples(book: str, questions: Sequence[Question], text: str, sources: Sequence[DataSource], facts: Facts,
                  chunking: TextChunking) -> list[TrainingExample]:
    """Examples of one book; raises if a test question would be trained on in its asked wording."""
    pairs = qa_examples(questions, facts) if "qa" in sources else []
    passages = text_examples(book, text, chunking) if "text" in sources else []
    leaks = find_test_leaks(pairs, questions)
    if leaks:
        raise ValueError(f"test questions would be trained on in their asked wording: {leaks[:5]}")
    return [*pairs, *passages]


def build_training_set(data_dir: Path, books: Sequence[str], sources: Sequence[DataSource], facts: Facts = "all",
                       chunking: TextChunking = TextChunking()) -> list[TrainingExample]:
    """Examples of the selected books, book by book; the trainer shuffles them."""
    examples: list[TrainingExample] = []
    for book in books:
        questions = read_questions(questions_path(data_dir, book))
        text = read_clean_text(data_dir, book) if "text" in sources else ""
        examples += book_examples(book, questions, text, sources, facts, chunking)
    return examples


def count_examples(examples: Sequence[TrainingExample]) -> dict[str, dict[str, int]]:
    """Counts per book and kind, e.g. {"lalka": {"qa": 1120, "text": 1439}}."""
    books = dict.fromkeys(example.book for example in examples)
    return {book: dict(Counter(example.kind for example in examples if example.book == book)) for book in books}
