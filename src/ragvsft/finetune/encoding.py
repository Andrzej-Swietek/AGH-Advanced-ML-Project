"""Token ids of training examples in the prompt format used at evaluation, loss masks and padded batches."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from ragvsft.books import BOOKS
from ragvsft.finetune.config import PromptFormat
from ragvsft.finetune.data import TrainingExample
from ragvsft.prompts import ChatTemplate, Message, bare_messages, completion_prompt, render_chat

IGNORE_INDEX = -100
"""Label of tokens left out of the loss (the Hugging Face convention)."""
ANSWER_MARKER = "@@ANSWER@@"


class Tokenizer(Protocol):
    @property
    def eos_token(self) -> str | None: ...

    def __call__(self, text: str, *, add_special_tokens: bool) -> Mapping[str, Sequence[int]]: ...


@dataclass(frozen=True, slots=True)
class EncodedExample:
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]

    @property
    def trained_tokens(self) -> int:
        return sum(label != IGNORE_INDEX for label in self.labels)


@dataclass(frozen=True, slots=True)
class PaddedBatch:
    input_ids: list[list[int]]
    attention_mask: list[list[int]]
    labels: list[list[int]]


def encode_example(prompt_ids: Sequence[int], target_ids: Sequence[int], max_length: int) -> EncodedExample:
    """Prompt and target tokens truncated to `max_length`; only the target counts towards the loss."""
    input_ids = (*prompt_ids, *target_ids)[:max_length]
    labels = ((IGNORE_INDEX,) * len(prompt_ids) + tuple(target_ids))[:max_length]
    return EncodedExample(input_ids, labels)


def pad_batch(examples: Sequence[EncodedExample], pad_token_id: int) -> PaddedBatch:
    """Right padding to the longest example of the batch."""
    length = max(len(example.input_ids) for example in examples)
    padding = [length - len(example.input_ids) for example in examples]
    return PaddedBatch(
        input_ids=[[*example.input_ids, *[pad_token_id] * pad] for example, pad in zip(examples, padding, strict=True)],
        attention_mask=[[1] * (length - pad) + [0] * pad for pad in padding],
        labels=[[*example.labels, *[IGNORE_INDEX] * pad] for example, pad in zip(examples, padding, strict=True)],
    )


def terminator_from_rendered(rendered: str, marker: str, fallback: str) -> str:
    """What the template writes after an assistant turn whose content is `marker`, e.g. `<|im_end|>`."""
    if marker not in rendered:
        return fallback
    return rendered.split(marker, 1)[1].rstrip() or fallback


def chat_terminator(template: ChatTemplate, eos_token: str) -> str:
    """The end-of-turn text the model learns to emit after an answer; EOS when the template shows none."""
    conversation: list[Message] = [{"role": "user", "content": "?"}, {"role": "assistant", "content": ANSWER_MARKER}]
    try:
        rendered = render_chat(template, conversation, add_generation_prompt=False)
    except Exception:  # a template that cannot render a finished assistant turn
        return eos_token
    return terminator_from_rendered(rendered, ANSWER_MARKER, eos_token)


@dataclass(frozen=True, slots=True)
class ExampleEncoder:
    template: ChatTemplate
    tokenizer: Tokenizer
    prompt_format: PromptFormat
    max_length: int
    terminator: str
    """Appended to every answer: the chat template's end of turn, or EOS."""

    def encode(self, example: TrainingExample) -> EncodedExample:
        if example.kind == "text":
            return encode_example((), self.token_ids(example.target, special_tokens=True), self.max_length)
        if self.prompt_format == "chat":
            prompt = render_chat(self.template, bare_messages(BOOKS[example.book], example.prompt))
            return self.encode_pair(prompt, example.target + self.terminator, prompt_special_tokens=False)
        return self.encode_pair(completion_prompt(example.prompt), f" {example.target}\n{self.terminator}",
                                prompt_special_tokens=True)

    def encode_pair(self, prompt: str, target: str, prompt_special_tokens: bool) -> EncodedExample:
        """Prompt and target are tokenised apart, as at inference, where generation starts after the prompt."""
        return encode_example(self.token_ids(prompt, prompt_special_tokens),
                              self.token_ids(target, special_tokens=False), self.max_length)

    def token_ids(self, text: str, special_tokens: bool) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=special_tokens)["input_ids"])


def example_encoder(template: ChatTemplate, tokenizer: Tokenizer, prompt_format: PromptFormat,
                    max_length: int) -> ExampleEncoder:
    """Chat prompts carry BOS in the template; completion prompts and book text get the tokenizer's special tokens."""
    eos_token = tokenizer.eos_token or ""
    terminator = chat_terminator(template, eos_token) if prompt_format == "chat" else eos_token
    return ExampleEncoder(template, tokenizer, prompt_format, max_length, terminator)
