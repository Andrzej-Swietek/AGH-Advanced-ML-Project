"""Hugging Face model loading and batched greedy generation (needs the `gpu` extra)."""
from __future__ import annotations

import gc
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from ragvsft.answers import RawAnswer, extract_answer
from ragvsft.prompts import Message, render_chat

Quantisation = Literal["none", "4bit", "8bit"]


@dataclass(frozen=True, slots=True)
class ModelConfig:
    model_id: str
    adapter_id: str | None = None
    quantisation: Quantisation = "none"
    max_new_tokens: int = 32
    batch_size: int = 16

    @property
    def label(self) -> str:
        """File-system friendly name of the model (and adapter)."""
        name = self.model_id if self.adapter_id is None else f"{self.model_id}+{self.adapter_id}"
        return name.replace("/", "__")


def quantisation_config(quantisation: Quantisation) -> BitsAndBytesConfig | None:
    if quantisation == "4bit":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    if quantisation == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


def load_base_model(model_id: str, **options: Any) -> Any:
    """The checkpoint as a causal LM; training and evaluation share it so that LoRA module names match."""
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, **options)
    except ValueError:  # multimodal checkpoints such as Qwen3.5 register only an image-text-to-text class
        return AutoModelForImageTextToText.from_pretrained(model_id, **options)


def load_processor(model_id: str) -> tuple[Any, Any]:
    """The processor (it owns the chat template) and its tokenizer; text-only checkpoints return the tokenizer twice."""
    processor = AutoProcessor.from_pretrained(model_id)
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return processor, tokenizer


def load_model(config: ModelConfig) -> Any:
    model = load_base_model(config.model_id, dtype="auto", device_map="auto",
                            quantization_config=quantisation_config(config.quantisation))
    if config.adapter_id is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, config.adapter_id)
    return model.eval()


class ChatModel:
    """Deterministic (greedy) generation. Chat prompts use the model's chat template with thinking disabled."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.processor, self.tokenizer = load_processor(config.model_id)
        self.tokenizer.padding_side = "left"
        self.model = load_model(config)

    def answer_chats(self, conversations: Sequence[Sequence[Message]]) -> list[RawAnswer]:
        return self._generate([self.render(conversation) for conversation in conversations], add_special_tokens=False)

    def complete(self, prompts: Sequence[str]) -> list[RawAnswer]:
        """Plain continuation, for base models without a chat template."""
        return self._generate(prompts, add_special_tokens=True)

    def render(self, conversation: Sequence[Message]) -> str:
        return render_chat(self.processor, conversation)

    def release(self) -> None:
        """Frees GPU memory so that the next model fits."""
        del self.model
        gc.collect()
        torch.cuda.empty_cache()

    def _generate(self, prompts: Sequence[str], add_special_tokens: bool) -> list[RawAnswer]:
        answers: list[RawAnswer] = []
        for start in range(0, len(prompts), self.config.batch_size):
            batch = list(prompts[start:start + self.config.batch_size])
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                add_special_tokens=add_special_tokens
            )
            inputs = inputs.to(self.model.device)
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs, 
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id
                )
            answers += [self._to_answer(tokens) for tokens in outputs[:, inputs["input_ids"].shape[1]:]]
        return answers

    def _to_answer(self, tokens: Any) -> RawAnswer:
        tokens = tokens[tokens != self.tokenizer.pad_token_id]
        raw = str(self.tokenizer.decode(tokens, skip_special_tokens=True))
        return RawAnswer(raw=raw, answer=extract_answer(self._parsed_content(tokens) or raw))

    def _parsed_content(self, tokens: Any) -> str | None:
        """Answer text from the processor's response parser (Gemma 4), when the model has one."""
        parse_response = getattr(self.processor, "parse_response", None)
        if parse_response is None:
            return None
        try:
            parsed = parse_response(self.tokenizer.decode(tokens, skip_special_tokens=False))
        except Exception:  # processors without a response schema raise here
            return None
        if isinstance(parsed, dict):
            return str(parsed.get("content") or parsed.get("text") or "") or None
        if isinstance(parsed, list):
            return " ".join(str(block.get("content", "")) if isinstance(block, dict) else str(block) for block in parsed)
        return str(parsed)
