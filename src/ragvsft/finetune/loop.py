"""The optimisation loop: gradient accumulation, mixed precision, clipping and a cosine learning-rate schedule."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any

import torch
from transformers import get_cosine_schedule_with_warmup

from ragvsft.finetune.config import TrainingSettings
from ragvsft.finetune.encoding import EncodedExample, pad_batch
from ragvsft.finetune.model import forward_accepts, trainable_parameters
from ragvsft.finetune.schedule import OptimiserStep

Log = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class StepLoss:
    step: int
    epoch: float
    loss: float
    learning_rate: float


@dataclass(frozen=True, slots=True)
class Optimiser:
    parameters: list[torch.nn.Parameter]
    adamw: torch.optim.AdamW
    scheduler: Any
    scaler: torch.amp.GradScaler
    max_grad_norm: float

    @property
    def learning_rate(self) -> float:
        return float(self.scheduler.get_last_lr()[0])

    def update(self) -> None:
        """Applies the accumulated gradients; the scaler skips the step when fp16 gradients overflowed."""
        self.scaler.unscale_(self.adamw)
        torch.nn.utils.clip_grad_norm_(self.parameters, self.max_grad_norm)
        self.scaler.step(self.adamw)
        self.scaler.update()
        self.scheduler.step()
        self.adamw.zero_grad(set_to_none=True)


def build_optimiser(parameters: list[torch.nn.Parameter], settings: TrainingSettings, total_steps: int,
                    dtype: torch.dtype) -> Optimiser:
    adamw = torch.optim.AdamW(parameters, lr=settings.learning_rate, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(adamw, round(total_steps * settings.warmup_ratio), total_steps)
    scaler = torch.amp.GradScaler(parameters[0].device.type, enabled=dtype == torch.float16)
    return Optimiser(parameters, adamw, scheduler, scaler, settings.max_grad_norm)


@dataclass(frozen=True, slots=True)
class BatchRunner:
    model: Any
    examples: Sequence[EncodedExample]
    pad_token_id: int
    device: torch.device
    dtype: torch.dtype
    with_token_types: bool
    """Gemma 3 style multimodal models require token type ids in training; 0 marks a text token."""

    def inputs(self, indices: Sequence[int]) -> dict[str, torch.Tensor]:
        batch = pad_batch([self.examples[index] for index in indices], self.pad_token_id)
        inputs = {name: torch.tensor(getattr(batch, name), device=self.device)
                  for name in ("input_ids", "attention_mask", "labels")}
        if self.with_token_types:
            inputs["token_type_ids"] = torch.zeros_like(inputs["input_ids"])
        return inputs

    def backward(self, indices: Sequence[int], scaler: torch.amp.GradScaler, accumulated_batches: int) -> float:
        """Adds the batch's share of the step's gradients and returns the batch loss."""
        with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            loss = self.model(**self.inputs(indices)).loss
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError(f"loss is {value}: fp16 overflow? Use a bf16 GPU (L4, A100) or a lower learning rate")
        scaler.scale(loss / accumulated_batches).backward()
        return value


def progress(recent: Sequence[StepLoss], total_steps: int) -> str:
    last = recent[-1]
    return (f"step {last.step}/{total_steps}  epoch {last.epoch:.2f}  loss {fmean(item.loss for item in recent):.4f}"
            f"  lr {last.learning_rate:.2e}")


def train(model: Any, examples: Sequence[EncodedExample], steps: Sequence[OptimiserStep], settings: TrainingSettings,
          dtype: torch.dtype, pad_token_id: int, log: Log) -> list[StepLoss]:
    """Runs every planned step and returns the loss of each one."""
    parameters = trainable_parameters(model)
    optimiser = build_optimiser(parameters, settings, len(steps), dtype)
    runner = BatchRunner(model, examples, pad_token_id, parameters[0].device, dtype,
                         forward_accepts(model, "token_type_ids"))
    history: list[StepLoss] = []
    model.train()
    for step in steps:
        losses = [runner.backward(batch, optimiser.scaler, len(step.batches)) for batch in step.batches]
        optimiser.update()
        history.append(StepLoss(step.number, step.epoch, fmean(losses), optimiser.learning_rate))
        if step.number % settings.log_every == 0 or step.number == len(steps):
            log(progress(history[-settings.log_every:], len(steps)))
    return history
