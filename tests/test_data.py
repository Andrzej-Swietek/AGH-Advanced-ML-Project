import json
from pathlib import Path

import pytest

from ragvsft.answers import extract_answer
from ragvsft.books import split_into_parts, strip_wolne_lektury_frame
from ragvsft.lotr import split_answer
from ragvsft.qa_build import build
from ragvsft.questions import Question, load_benchmark, read_questions, write_questions
from ragvsft.retrieval import chunk_words


def test_strip_wolne_lektury_frame_keeps_only_the_text() -> None:
    raw = "Autor\r\n\r\nTytuł\r\n\r\nISBN 978-83-288-2495-9\r\n\r\nPierwsze zdanie.\r\n\r\n-----\r\nTa lektura...\r\n"
    assert strip_wolne_lektury_frame(raw) == "Pierwsze zdanie.\n"


def test_split_into_parts_keeps_paragraphs_whole() -> None:
    text = "\n\n".join(f"paragraph {index} " * 10 for index in range(9)) + "\n"
    parts = split_into_parts(text, 3)
    assert len(parts) == 3
    assert "".join(parts).count("paragraph") == text.count("paragraph")


@pytest.mark.parametrize(("raw", "expected"), [
    ("Rivendell (Imladris).", ("Rivendell", ("Imladris",))),
    ("The Istari (wizards; Maiar).", ("The Istari", ("wizards", "Maiar"))),
    ("Harfoot (also Stoor, Fallohide).", ("Harfoot", ("Stoor", "Fallohide"))),
    ("Narvi (a Dwarf).", ("Narvi", ())),
    ("Camouflage/concealment.", ("Camouflage", ("concealment",))),
    ("“The Scouring of the Shire.”", ("The Scouring of the Shire", ())),
])
def test_split_answer_turns_parentheses_into_aliases(raw: str, expected: tuple[str, tuple[str, ...]]) -> None:
    assert split_answer(raw) == expected


def test_chunk_words_matches_previous_group_windows() -> None:
    words = [f"w{index}" for index in range(50)]
    chunks = chunk_words(" ".join(words), chunk_size=25, overlap=5)
    assert [chunk.split()[0] for chunk in chunks] == ["w0", "w20", "w40"]
    assert chunks[-1].split()[-1] == "w49"
    assert chunk_words("", 25, 5) == []


@pytest.mark.parametrize(("raw", "expected"), [
    ("Strider.\nQuestion: next", "Strider."),
    ("<think>hmm</think>\nIzabelin", "Izabelin"),
    ("Odpowiedź: Rzecki", "Rzecki"),
    ("Answer: Gimli\n", "Gimli"),
])
def test_extract_answer(raw: str, expected: str) -> None:
    assert extract_answer(raw) == expected


def test_questions_round_trip_and_test_wording(tmp_path: Path) -> None:
    question = Question(id="x-1", book="lalka", question="Q?", answer="A", aliases=("B",), paraphrase="P?", split="test")
    write_questions(tmp_path / "qa" / "lalka.jsonl", [question])
    assert read_questions(tmp_path / "qa" / "lalka.jsonl") == [question]
    assert load_benchmark(tmp_path, ["lalka"])[0].wording() == "P?"


def test_build_rejects_missing_evidence_and_duplicates(tmp_path: Path) -> None:
    (tmp_path / "books" / "parts").mkdir(parents=True)
    (tmp_path / "qa" / "raw").mkdir(parents=True)
    (tmp_path / "books" / "parts" / "lalka_part01.txt").write_text("Wokulski kupił „dom” Łęckich za dziewięćdziesiąt tysięcy.", encoding="utf-8")
    good = {"question": "Ile zapłacił?", "answer": "dziewięćdziesiąt tysięcy", "aliases": [], "paraphrase": "Za ile kupił?",
            "evidence": 'kupił "dom" Łęckich za dziewięćdziesiąt tysięcy', "category": "liczba"}
    invented = {**good, "question": "Inne?", "evidence": "tego zdania nie ma w tekście"}
    lines = [json.dumps(record, ensure_ascii=False) for record in (good, good, invented)]
    (tmp_path / "qa" / "raw" / "lalka_part01.jsonl").write_text("\n".join(lines), encoding="utf-8")
    report = build(tmp_path)
    assert [question.id for question in report.kept["lalka"]] == ["lalka-p01-r1-001"]
    assert report.reasons == {"duplicate question": 1, "evidence not found in text": 1, "broken JSON line": 0}
