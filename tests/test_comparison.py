import json
from pathlib import Path

import pytest

from ragvsft.comparison import comparison_table, load_result_rows, method_name, model_and_adapter


@pytest.mark.parametrize(("setting", "adapter", "expected"), [
    ("bare", None, "bare"),
    ("rag", None, "rag"),
    ("bare", "adapters/Qwen__Qwen3.5-2B/qa", "finetuned[qa]"),
    ("rag", "adapters/Qwen__Qwen3.5-2B/qa", "finetuned[qa]+rag"),
    ("completion", "cwestbrook/lotrdata", "completion[lotrdata]"),
])
def test_method_name(setting: str, adapter: str | None, expected: str) -> None:
    assert method_name(setting, adapter) == expected


def test_model_and_adapter_fall_back_to_the_run_label() -> None:
    assert model_and_adapter({"model": "Qwen__Qwen3.5-2B", "parameters": {}}) == ("Qwen/Qwen3.5-2B", None)
    assert model_and_adapter({"model": "Qwen__Qwen3.5-2B+adapters__x__qa", "parameters": {}}) == (
        "Qwen/Qwen3.5-2B", "adapters/x/qa")
    assert model_and_adapter({"model": "ignored", "parameters": {"model_id": "m", "adapter_id": "a"}}) == ("m", "a")


def test_load_result_rows_name_the_method_of_each_run(tmp_path: Path) -> None:
    run = tmp_path / "rag" / "Qwen__Qwen3.5-2B+adapters__Qwen__Qwen3.5-2B__qa"
    run.mkdir(parents=True)
    summary = {"setting": "rag", "model": run.name, "parameters": {"model_id": "Qwen/Qwen3.5-2B",
                                                                    "adapter_id": "adapters/Qwen__Qwen3.5-2B/qa"},
               "results": {"lalka": {"count": 144, "lenient": 0.5}}}
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    [row] = load_result_rows(tmp_path)
    assert (row["model_id"], row["method"], row["book"], row["lenient"]) == (
        "Qwen/Qwen3.5-2B", "finetuned[qa]+rag", "lalka", 0.5)


def test_comparison_table_orders_methods_per_model() -> None:
    def row(method: str, book: str, lenient: float) -> dict[str, object]:
        return {"model_id": "Qwen/Qwen3.5-2B", "method": method, "book": book, "lenient": lenient, "count": 144}

    rows = [row("finetuned[qa]+rag", "lalka", 0.6), row("rag", "lalka", 0.5), row("bare", "lalka", 0.1),
            row("finetuned[qa]", "lalka", 0.4), row("bare", "ALL", 0.1)]
    lines = comparison_table(rows).splitlines()
    assert lines[:2] == ["| model | method | lalka | ALL |", "| --- | --- | --- | --- |"]
    assert [line.split(" | ")[1] for line in lines[2:6]] == ["bare", "rag", "finetuned[qa]", "finetuned[qa]+rag"]
    assert lines[2] == "| Qwen/Qwen3.5-2B | bare | 10.0% | 10.0% |"
    assert lines[3] == "| Qwen/Qwen3.5-2B | rag | 50.0% |  |"
    assert lines[-1] == "lenient; questions: lalka 144, ALL 144"


def test_comparison_table_rejects_an_unknown_metric() -> None:
    with pytest.raises(ValueError, match="accuracy"):
        comparison_table([], "accuracy")
