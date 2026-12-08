"""Book registry and preparation of source texts (cleaning, splitting into parts for question generation)."""
from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Language = Literal["en", "pl"]
SourceFormat = Literal["wolne-lektury", "plain"]

WOLNE_LEKTURY_ISBN_LINE = re.compile(r"^ISBN [0-9-]+$", re.MULTILINE)
WOLNE_LEKTURY_FOOTER = "\n-----\n"
LONG_LINE_WIDTH = 400


@dataclass(frozen=True, slots=True)
class Book:
    key: str
    title: str
    language: Language
    raw_files: tuple[str, ...]
    source_format: SourceFormat
    part_count: int


BOOKS: dict[str, Book] = {
    book.key: book
    for book in (
        Book("lotr", "The Lord of the Rings by J.R.R. Tolkien", "en",
             ("the-lord-of-the-rings.txt",), "plain", 16),
        Book("lalka", "„Lalka” Bolesława Prusa", "pl",
             ("lalka-tom-pierwszy.txt", "lalka-tom-drugi.txt"), "wolne-lektury", 8),
        Book("pan-tadeusz", "„Pan Tadeusz” Adama Mickiewicza", "pl",
             ("pan-tadeusz.txt",), "wolne-lektury", 4),
    )
}


@dataclass(frozen=True, slots=True)
class PreparedBook:
    book: Book
    clean_path: Path
    part_paths: tuple[Path, ...]


def clean_text_path(data_dir: Path, book_key: str) -> Path:
    return data_dir / "books" / "clean" / f"{book_key}.txt"


def part_path(data_dir: Path, book_key: str, part: str) -> Path:
    return data_dir / "books" / "parts" / f"{book_key}_{part}.txt"


def read_clean_text(data_dir: Path, book_key: str) -> str:
    return clean_text_path(data_dir, book_key).read_text(encoding="utf-8")


def strip_wolne_lektury_frame(raw_text: str) -> str:
    """Drops the Wolne Lektury header (up to the ISBN line) and the licence footer."""
    text = raw_text.replace("\r\n", "\n")
    isbn_line = WOLNE_LEKTURY_ISBN_LINE.search(text)
    if isbn_line is None:
        raise ValueError("no ISBN line: not a Wolne Lektury TXT file")
    return text[isbn_line.end():text.index(WOLNE_LEKTURY_FOOTER)].strip() + "\n"


def normalise_plain_text(raw_text: str) -> str:
    lines = (line.rstrip() for line in raw_text.replace("\r\n", "\n").split("\n"))
    return "\n".join(lines).strip() + "\n"


def wrap_long_lines(text: str, width: int = LONG_LINE_WIDTH) -> str:
    return "\n".join(textwrap.fill(line, width=width) if len(line) > width else line for line in text.split("\n"))


def split_into_parts(text: str, part_count: int) -> list[str]:
    """Splits at paragraph boundaries into `part_count` parts of roughly equal length."""
    paragraphs = [paragraph for paragraph in re.split(r"\n\s*\n", text) if paragraph.strip()]
    target_length = len(text) / part_count
    parts: list[list[str]] = [[]]
    current_length = 0
    for paragraph in paragraphs:
        parts[-1].append(paragraph)
        current_length += len(paragraph)
        if current_length >= target_length and len(parts) < part_count:
            parts.append([])
            current_length = 0
    return ["\n\n".join(part) + "\n" for part in parts if part]


def prepare_book(data_dir: Path, book: Book) -> PreparedBook:
    raw_texts = [(data_dir / "books" / "raw" / name).read_text(encoding="utf-8") for name in book.raw_files]
    cleaner = strip_wolne_lektury_frame if book.source_format == "wolne-lektury" else normalise_plain_text
    clean_text = wrap_long_lines("\n\n".join(cleaner(raw_text) for raw_text in raw_texts))
    clean_path = clean_text_path(data_dir, book.key)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_path.write_text(clean_text, encoding="utf-8")
    part_paths = []
    for index, part_text in enumerate(split_into_parts(clean_text, book.part_count), start=1):
        path = part_path(data_dir, book.key, f"part{index:02d}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(part_text, encoding="utf-8")
        part_paths.append(path)
    return PreparedBook(book, clean_path, tuple(part_paths))
