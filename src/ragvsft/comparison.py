"""Saved runs side by side: bare, RAG, fine-tuned and fine-tuned + RAG, per model and book."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ragvsft.books import BOOKS
from ragvsft.evaluation import ALL_BOOKS
from ragvsft.scoring import METRICS

Row = Mapping[str, Any]
METHOD_RANKS = {"bare": 0, "rag": 1}
FINETUNED_RANK = 2
OTHER_RANK = 3


def method_name(setting: str, adapter_id: str | None) -> str:
    """bare, rag, finetuned[qa], finetuned[qa]+rag; other settings keep their name, e.g. completion[lotrdata]."""
    if adapter_id is None:
        return setting
    adapter = Path(adapter_id).name
    return {"bare": f"finetuned[{adapter}]", "rag": f"finetuned[{adapter}]+rag"}.get(setting, f"{setting}[{adapter}]")


def model_and_adapter(summary: Row) -> tuple[str, str | None]:
    """From the run's parameters, else from its `<model>+<adapter>` label (runs saved without parameters)."""
    parameters = summary.get("parameters", {})
    if "model_id" in parameters:
        return parameters["model_id"], parameters.get("adapter_id")
    model, _, adapter = summary["model"].partition("+")
    return model.replace("__", "/"), adapter.replace("__", "/") or None


def summary_rows(summary: Row) -> list[dict[str, Any]]:
    """One row per book of a saved summary.json."""
    model_id, adapter_id = model_and_adapter(summary)
    run = {"setting": summary["setting"], "model": summary["model"], "model_id": model_id, "adapter": adapter_id,
           "method": method_name(summary["setting"], adapter_id)}
    return [{**run, "book": book, **metrics} for book, metrics in summary["results"].items()]


def load_result_rows(output_dir: Path) -> list[dict[str, Any]]:
    """Rows of every `<output_dir>/<setting>/<model>/summary.json`, ready for a DataFrame."""
    paths = sorted(output_dir.glob("*/*/summary.json"))
    return [row for path in paths for row in summary_rows(json.loads(path.read_text(encoding="utf-8")))]


def method_order(method: str) -> tuple[int, str]:
    """Sorts each adapter's run right before its +rag run."""
    rank = METHOD_RANKS.get(method, FINETUNED_RANK if method.startswith("finetuned[") else OTHER_RANK)
    return rank, method


def format_metric(metric: str, value: float) -> str:
    return f"{value:.2f}" if metric == "f1" else f"{value:.1%}"


def table_line(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def table_books(rows: Sequence[Row]) -> list[str]:
    present = {row["book"] for row in rows}
    return [book for book in (*BOOKS, ALL_BOOKS) if book in present]


def question_counts(rows: Sequence[Row], books: Sequence[str]) -> str:
    """Questions behind each column; several numbers mean that runs used different `--limit` values."""
    counts = {book: sorted({row["count"] for row in rows if row["book"] == book}) for book in books}
    return "questions: " + ", ".join(f"{book} {'/'.join(map(str, numbers))}" for book, numbers in counts.items())


def comparison_table(rows: Sequence[Row], metric: str = "lenient") -> str:
    """Markdown table with one line per (model, method) and one `metric` column per book, plus ALL."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}, expected one of {METRICS}")
    books = table_books(rows)
    cells = {(row["model_id"], row["method"], row["book"]): format_metric(metric, row[metric]) for row in rows}
    runs = sorted({(row["model_id"], row["method"]) for row in rows}, key=lambda run: (run[0], method_order(run[1])))
    body = [table_line([model, method, *(cells.get((model, method, book), "") for book in books)])
            for model, method in runs]
    header = [table_line(["model", "method", *books]), table_line(["---"] * (len(books) + 2))]
    return "\n".join([*header, *body, "", f"{metric}; {question_counts(rows, books)}"])
