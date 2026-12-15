"""Command line entry point: `ragvsft <command>`; run `ragvsft <command> --help` for options."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ragvsft.books import BOOKS, prepare_book
from ragvsft.comparison import comparison_table, load_result_rows
from ragvsft.finetune.cli import add_finetune_command
from ragvsft.lotr import convert
from ragvsft.prompts import bare_messages, completion_prompt, rag_messages
from ragvsft.qa_build import build
from ragvsft.questions import Question, load_benchmark, questions_path, write_questions
from ragvsft.scoring import METRICS

SETTINGS = ("bare", "rag", "completion")


def prepare_books(arguments: argparse.Namespace) -> None:
    for book_key in arguments.books:
        prepared = prepare_book(arguments.data_dir, BOOKS[book_key])
        print(f"{book_key}: {prepared.clean_path} and {len(prepared.part_paths)} parts")


def build_qa(arguments: argparse.Namespace) -> None:
    report = build(arguments.data_dir)
    for book, questions in report.kept.items():
        test_count = sum(question.split == "test" for question in questions)
        print(f"{book}: kept {len(questions)} (train {len(questions) - test_count}, test {test_count})")
    print(f"rejected {len(report.rejected)}: {dict(report.reasons)}")


def convert_lotr(arguments: argparse.Namespace) -> None:
    questions = convert(arguments.csv)
    write_questions(questions_path(arguments.data_dir, "lotr"), questions)
    in_book = sum(question.in_book for question in questions)
    print(f"wrote {len(questions)} LOTR questions ({in_book} answerable from the book)")


def show_prompts(setting: str, questions: Sequence[Question]) -> None:
    for question in questions[:: max(1, len(questions) // 3)][:3]:
        book = BOOKS[question.book]
        if setting == "completion":
            print(f"\n[{book.key}] {completion_prompt(question.wording())!r}")
            continue
        messages = bare_messages(book, question.wording()) if setting == "bare" else rag_messages(
            book, question.wording(), ["<retrieved passage 1>", "<retrieved passage 2>"])
        print(f"\n[{book.key}] gold: {question.answer}")
        for message in messages:
            print(f"  {message['role'].upper()}: {message['content']}")


def evaluate_model(arguments: argparse.Namespace) -> None:
    questions = load_benchmark(arguments.data_dir, arguments.books, "test", arguments.include_off_book, arguments.limit)
    print(f"{len(questions)} test questions from {', '.join(arguments.books)}")
    if arguments.dry_run:
        show_prompts(arguments.setting, questions)
        return

    from ragvsft.evaluation import Answerer, BareAnswerer, CompletionAnswerer, RagAnswerer, evaluate, format_summary
    from ragvsft.generation import ChatModel, ModelConfig
    from ragvsft.retrieval import RetrievalConfig, build_indexes

    config = ModelConfig(arguments.model, arguments.adapter, arguments.quantisation, arguments.max_new_tokens,
                         arguments.batch_size)
    model = ChatModel(config)
    parameters: dict[str, Any] = {"model_id": arguments.model, "adapter_id": arguments.adapter,
                                  "quantisation": arguments.quantisation, "limit": arguments.limit}
    answerer: Answerer
    if arguments.setting == "rag":
        retrieval = RetrievalConfig(arguments.chunk_words, arguments.chunk_overlap, arguments.top_k)
        answerer = RagAnswerer(model, build_indexes(arguments.data_dir, arguments.books, retrieval), retrieval.top_k)
        parameters |= {"chunk_words": retrieval.chunk_words, "chunk_overlap": retrieval.chunk_overlap, "top_k": retrieval.top_k}
    elif arguments.setting == "completion":
        answerer = CompletionAnswerer(model)
    else:
        answerer = BareAnswerer(model)
    run = evaluate(answerer, questions, config.label, parameters)
    print(format_summary(run.summary()))
    print(f"saved to {run.save(arguments.output_dir)}")


def compare(arguments: argparse.Namespace) -> None:
    table = comparison_table(load_result_rows(arguments.output_dir), arguments.metric)
    print(table)
    if arguments.save is not None:
        arguments.save.parent.mkdir(parents=True, exist_ok=True)
        arguments.save.write_text(table + "\n", encoding="utf-8")


def add_compare_command(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    comparison = commands.add_parser("compare", help="table of saved results: bare, RAG, fine-tuned, fine-tuned + RAG")
    comparison.add_argument("--output-dir", type=Path, default=Path("outputs"))
    comparison.add_argument("--metric", choices=METRICS, default="lenient")
    comparison.add_argument("--save", type=Path, help="also write the table to this Markdown file")
    comparison.set_defaults(handler=compare)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="ragvsft", description=__doc__)
    root.add_argument("--data-dir", type=Path, default=Path("data"))
    commands = root.add_subparsers(required=True)

    prepare = commands.add_parser("prepare-books", help="clean book texts and split them into parts")
    prepare.add_argument("--books", nargs="+", default=list(BOOKS), choices=list(BOOKS))
    prepare.set_defaults(handler=prepare_books)

    commands.add_parser("build-qa", help="validate and merge generated questions").set_defaults(handler=build_qa)

    lotr = commands.add_parser("convert-lotr", help="convert the previous group's LOTR trivia CSV")
    lotr.add_argument("--csv", type=Path, default=Path("data/qa/source/lotr_trivia.csv"))
    lotr.set_defaults(handler=convert_lotr)

    evaluation = commands.add_parser("eval", help="answer and score the test questions")
    evaluation.add_argument("--setting", choices=SETTINGS, default="bare")
    evaluation.add_argument("--model", required=True, help="Hugging Face model id")
    evaluation.add_argument("--adapter", help="LoRA adapter id loaded on top of the model")
    evaluation.add_argument("--books", nargs="+", default=list(BOOKS), choices=list(BOOKS))
    evaluation.add_argument("--limit", type=int, help="first N questions per book (smoke test)")
    evaluation.add_argument("--quantisation", choices=("none", "4bit", "8bit"), default="none")
    evaluation.add_argument("--batch-size", type=int, default=16)
    evaluation.add_argument("--max-new-tokens", type=int, default=32)
    evaluation.add_argument("--top-k", type=int, default=3)
    evaluation.add_argument("--chunk-words", type=int, default=25)
    evaluation.add_argument("--chunk-overlap", type=int, default=5)
    evaluation.add_argument("--include-off-book", action="store_true", help="also ask LOTR film and meta questions")
    evaluation.add_argument("--output-dir", type=Path, default=Path("outputs"))
    evaluation.add_argument("--dry-run", action="store_true", help="show prompts without loading a model")
    evaluation.set_defaults(handler=evaluate_model)

    add_finetune_command(commands)
    add_compare_command(commands)
    return root


def main(argv: Sequence[str] | None = None) -> None:
    arguments = parser().parse_args(argv)
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
