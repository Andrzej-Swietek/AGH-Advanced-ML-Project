"""Fine-tuning entry point: encode, train, save the adapter with training.json (needs the `gpu` extra)."""
from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from ragvsft.finetune.config import FinetuneConfig
from ragvsft.finetune.data import TrainingExample, count_examples
from ragvsft.finetune.encoding import EncodedExample, ExampleEncoder, example_encoder
from ragvsft.finetune.loop import Log, StepLoss, train
from ragvsft.finetune.model import free_accelerator_memory, load_trainable_model, trainable_parameters, training_dtype
from ragvsft.finetune.schedule import plan_steps
from ragvsft.generation import load_processor


@dataclass(frozen=True, slots=True)
class TrainingOutcome:
    dtype: str
    trained_examples: int
    trainable_parameters: int
    history: tuple[StepLoss, ...]


def encode_all(encoder: ExampleEncoder, examples: Sequence[TrainingExample]) -> list[EncodedExample]:
    """Drops examples whose target lies entirely past `max_length`."""
    encoded = [example for example in map(encoder.encode, examples) if example.trained_tokens > 0]
    if not encoded:
        raise ValueError("no example has a target token within max_length")
    return encoded


def preview(tokenizer: Any, encoder: ExampleEncoder, examples: Sequence[TrainingExample]) -> str:
    """The first question-answer example as the model sees it, and the part the loss covers."""
    example = encoder.encode(next((example for example in examples if example.kind == "qa"), examples[0]))
    trained = [token for token, label in zip(example.input_ids, example.labels, strict=True) if label >= 0]
    return f"training text: {tokenizer.decode(list(example.input_ids))!r}\nloss on: {tokenizer.decode(trained)!r}"


def train_adapter(config: FinetuneConfig, examples: Sequence[TrainingExample], log: Log) -> TrainingOutcome:
    """Trains and saves the adapter to `config.output_dir`."""
    torch.manual_seed(config.training.seed)
    dtype = training_dtype(config.precision)
    template, tokenizer = load_processor(config.model_id)
    encoder = example_encoder(template, tokenizer, config.prompt_format, config.max_length)
    encoded = encode_all(encoder, examples)
    log(preview(tokenizer, encoder, examples))
    model = load_trainable_model(config, dtype)
    steps = plan_steps(len(encoded), config.training)
    log(f"{len(encoded)} examples, {config.training.epochs} epochs, {len(steps)} optimiser steps, {dtype}")
    history = train(model, encoded, steps, config.training, dtype, tokenizer.pad_token_id, log)
    model.save_pretrained(config.output_dir)
    parameter_count = sum(parameter.numel() for parameter in trainable_parameters(model))
    return TrainingOutcome(str(dtype), len(encoded), parameter_count, tuple(history))


def training_report(config: FinetuneConfig, examples: Sequence[TrainingExample], outcome: TrainingOutcome,
                    seconds: float, metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "config": config.to_json(),
        "examples": count_examples(examples),
        **asdict(outcome),
        "seconds": round(seconds),
        **metadata,
    }


def finetune(config: FinetuneConfig, examples: Sequence[TrainingExample], metadata: Mapping[str, Any] | None = None,
             log: Log = print) -> Path:
    """Trains a LoRA adapter, writes it with training.json to `config.output_dir` and frees GPU memory."""
    started = time.perf_counter()
    try:
        outcome = train_adapter(config, examples, log)
    finally:
        free_accelerator_memory()
    report = training_report(config, examples, outcome, time.perf_counter() - started, metadata or {})
    (config.output_dir / "training.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return config.output_dir
