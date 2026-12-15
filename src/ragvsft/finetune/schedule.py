"""Which examples go into which batch and optimiser step; the same seed gives the same plan."""
from __future__ import annotations

import random
from dataclasses import dataclass

from ragvsft.finetune.config import TrainingSettings


@dataclass(frozen=True, slots=True)
class OptimiserStep:
    number: int
    epoch: float
    """Epochs completed after this step, e.g. 1.5."""
    batches: tuple[tuple[int, ...], ...]
    """Example indices of each batch whose gradients are accumulated in this step."""


def epoch_batches(example_count: int, batch_size: int, rng: random.Random) -> list[tuple[int, ...]]:
    order = rng.sample(range(example_count), example_count)
    return [tuple(order[start:start + batch_size]) for start in range(0, example_count, batch_size)]


def epoch_steps(epoch: int, batches: list[tuple[int, ...]], accumulation: int,
                first_number: int) -> list[OptimiserStep]:
    """The last step of an epoch may accumulate fewer batches."""
    starts = range(0, len(batches), accumulation)
    return [
        OptimiserStep(first_number + index, round(epoch + min(start + accumulation, len(batches)) / len(batches), 3),
                      tuple(batches[start:start + accumulation]))
        for index, start in enumerate(starts)
    ]


def plan_steps(example_count: int, settings: TrainingSettings) -> list[OptimiserStep]:
    rng = random.Random(settings.seed)
    steps: list[OptimiserStep] = []
    for epoch in range(settings.epochs):
        batches = epoch_batches(example_count, settings.batch_size, rng)
        steps += epoch_steps(epoch, batches, settings.gradient_accumulation, first_number=len(steps) + 1)
    return steps
