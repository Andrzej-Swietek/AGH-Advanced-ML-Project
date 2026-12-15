"""The `ragvsft finetune` command."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ragvsft.books import BOOKS
from ragvsft.finetune.config import (
    DEFAULT_MAX_LENGTH,
    FinetuneConfig,
    LoraSettings,
    TrainingSettings,
    default_adapter_dir,
)
from ragvsft.finetune.data import DATA_SOURCES, TextChunking, TrainingExample, build_training_set, count_examples

PREVIEW_COUNT = 3
PREVIEW_CHARACTERS = 200


def finetune_config(arguments: argparse.Namespace) -> FinetuneConfig:
    output_dir = arguments.output_dir or default_adapter_dir(arguments.model, arguments.data, arguments.facts,
                                                             arguments.prompt_format)
    lora = LoraSettings(arguments.lora_rank, arguments.lora_alpha, arguments.lora_dropout, tuple(arguments.lora_targets))
    training = TrainingSettings(epochs=arguments.epochs, batch_size=arguments.batch_size,
                                gradient_accumulation=arguments.gradient_accumulation,
                                learning_rate=arguments.learning_rate, seed=arguments.seed)
    return FinetuneConfig(arguments.model, output_dir, arguments.prompt_format, arguments.quantisation,
                          arguments.precision, arguments.max_length, lora=lora, training=training)


def data_options(arguments: argparse.Namespace) -> dict[str, Any]:
    """What training.json records about the data, next to the training settings."""
    return {"books": arguments.books, "sources": arguments.data, "facts": arguments.facts,
            "text_chunk_words": arguments.text_chunk_words, "text_chunk_overlap": arguments.text_chunk_overlap}


def describe_examples(examples: Sequence[TrainingExample]) -> str:
    counts = [f"{book}: " + ", ".join(f"{count} {kind}" for kind, count in kinds.items())
              for book, kinds in count_examples(examples).items()]
    samples = [f"[{example.kind} {example.source_id}] {example.prompt!r} -> {example.target[:PREVIEW_CHARACTERS]!r}"
               for example in examples[:: max(1, len(examples) // PREVIEW_COUNT)][:PREVIEW_COUNT]]
    return "\n".join([*counts, "", *samples])


def evaluation_command(config: FinetuneConfig) -> str:
    setting = "completion" if config.prompt_format == "completion" else "bare"
    return f"ragvsft eval --setting {setting} --model {config.model_id} --adapter {config.output_dir}"


def run_finetune(arguments: argparse.Namespace) -> None:
    chunking = TextChunking(arguments.text_chunk_words, arguments.text_chunk_overlap)
    examples = build_training_set(arguments.data_dir, arguments.books, arguments.data, arguments.facts, chunking)
    config = finetune_config(arguments)
    print(describe_examples(examples))
    if arguments.dry_run:
        print(f"\nadapter would be saved to {config.output_dir}")
        return

    from ragvsft.finetune.run import finetune

    finetune(config, examples, {"data": data_options(arguments)})
    print(f"adapter saved to {config.output_dir}; evaluate it with\n  {evaluation_command(config)}")


def add_data_arguments(group: argparse._ArgumentGroup) -> None:
    chunking = TextChunking()
    group.add_argument("--data", nargs="+", choices=DATA_SOURCES, default=["qa"],
                       help="qa: question-answer pairs; text: the book itself (unsupervised)")
    group.add_argument("--books", nargs="+", default=list(BOOKS), choices=list(BOOKS))
    group.add_argument("--facts", choices=("all", "train"), default="all",
                       help="all: also the facts of test questions, in their non-test wording; train: train split only")
    group.add_argument("--text-chunk-words", type=int, default=chunking.words)
    group.add_argument("--text-chunk-overlap", type=int, default=chunking.overlap)


def add_model_arguments(group: argparse._ArgumentGroup) -> None:
    lora = LoraSettings()
    group.add_argument("--model", required=True, help="Hugging Face model id")
    group.add_argument("--prompt-format", choices=("chat", "completion"), default="chat",
                       help="chat: the bare setting's prompt; completion: `Question: ... Answer:` for base models")
    group.add_argument("--quantisation", choices=("none", "4bit", "8bit"), default="none", help="4bit: QLoRA")
    group.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    group.add_argument("--lora-rank", type=int, default=lora.rank)
    group.add_argument("--lora-alpha", type=int, default=lora.alpha)
    group.add_argument("--lora-dropout", type=float, default=lora.dropout)
    group.add_argument("--lora-targets", nargs="+", default=[],
                       help="module name suffixes, e.g. q_proj v_proj; default: every linear layer of the decoder")


def add_training_arguments(group: argparse._ArgumentGroup) -> None:
    training = TrainingSettings()
    group.add_argument("--epochs", type=int, default=training.epochs)
    group.add_argument("--learning-rate", type=float, default=training.learning_rate)
    group.add_argument("--batch-size", type=int, default=training.batch_size)
    group.add_argument("--gradient-accumulation", type=int, default=training.gradient_accumulation)
    group.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH, help="tokens per example")
    group.add_argument("--seed", type=int, default=training.seed)


def add_finetune_command(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    tuning = commands.add_parser("finetune", help="train a LoRA adapter on question-answer pairs and/or book text")
    add_data_arguments(tuning.add_argument_group("training data"))
    add_model_arguments(tuning.add_argument_group("model and LoRA"))
    add_training_arguments(tuning.add_argument_group("optimisation"))
    tuning.add_argument("--output-dir", type=Path, help="default: adapters/<model>/<data>")
    tuning.add_argument("--dry-run", action="store_true", help="show the training data without loading a model")
    tuning.set_defaults(handler=run_finetune)
