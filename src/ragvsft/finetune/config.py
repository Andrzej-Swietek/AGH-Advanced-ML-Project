"""Fine-tuning settings and the default adapter location; plain Python, so the CLI builds them without a GPU."""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ragvsft.finetune.data import DATA_SOURCES, DataSource, Facts

if TYPE_CHECKING:
    from ragvsft.generation import Quantisation

PromptFormat = Literal["chat", "completion"]
Precision = Literal["auto", "bf16", "fp16", "fp32"]
DECODER_LAYER = re.compile(r"(^|\.)layers\.\d+\.")
NON_TEXT_TOWERS = ("vision", "visual", "audio")
DEFAULT_MAX_LENGTH = 512


@dataclass(frozen=True, slots=True)
class LoraSettings:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    targets: tuple[str, ...] = ()
    """Module name suffixes for PEFT; empty: every linear layer of the decoder blocks."""


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    epochs: int = 3
    batch_size: int = 8
    gradient_accumulation: int = 2
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    seed: int = 42
    log_every: int = 10


@dataclass(frozen=True, slots=True)
class FinetuneConfig:
    model_id: str
    output_dir: Path
    prompt_format: PromptFormat = "chat"
    quantisation: Quantisation = "none"
    precision: Precision = "auto"
    """`auto`: bf16 on GPUs that support it (L4, A100), fp16 on older ones (T4), fp32 on CPU."""
    max_length: int = DEFAULT_MAX_LENGTH
    activation_checkpointing: bool = True
    lora: LoraSettings = field(default_factory=LoraSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "output_dir": str(self.output_dir)}


def is_default_lora_target(module_name: str) -> bool:
    """A layer of the language model's decoder blocks, not of a vision or audio tower."""
    return DECODER_LAYER.search(module_name) is not None and not any(
        tower in module_name for tower in NON_TEXT_TOWERS)


def adapter_name(sources: Sequence[DataSource], facts: Facts, prompt_format: PromptFormat) -> str:
    """`qa`, `qa-text`, `qa-train-facts`, `text-completion`, ..."""
    parts: list[str] = [source for source in DATA_SOURCES if source in sources]
    if "qa" in sources and facts == "train":
        parts.append("train-facts")
    if prompt_format == "completion":
        parts.append("completion")
    return "-".join(parts)


def default_adapter_dir(model_id: str, sources: Sequence[DataSource], facts: Facts,
                        prompt_format: PromptFormat) -> Path:
    return Path("adapters") / model_id.replace("/", "__") / adapter_name(sources, facts, prompt_format)
