"""Hugging Face model wrapper: loading (optionally quantised or with a LoRA adapter) and batched greedy generation.

Needs the `gpu` extra.
"""
from __future__ import annotations

import gc
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from ragvsft.answers import RawAnswer, extract_answer
from ragvsft.prompts import Message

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


def load_model(config: ModelConfig) -> Any:
    options = {"dtype": "auto", "device_map": "auto", "quantization_config": quantisation_config(config.quantisation)}
    try:
        model = AutoModelForCausalLM.from_pretrained(config.model_id, **options)
    except ValueError:  # multimodal checkpoints such as Qwen3.5 register only an image-text-to-text class
        model = AutoModelForImageTextToText.from_pretrained(config.model_id, **options)
    if config.adapter_id is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, config.adapter_id)
    return model.eval()


class ChatModel:
    """Deterministic (greedy) generation. Chat prompts use the model's chat template with thinking disabled."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.processor = AutoProcessor.from_pretrained(config.model_id)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = load_model(config)

    def answer_chats(self, conversations: Sequence[Sequence[Message]]) -> list[RawAnswer]:
        return self._generate([self.render(conversation) for conversation in conversations], add_special_tokens=False)

    def complete(self, prompts: Sequence[str]) -> list[RawAnswer]:
        """Plain continuation, for base models without a chat template."""
        return self._generate(prompts, add_special_tokens=True)

    def render(self, conversation: Sequence[Message]) -> str:
        """Chat template text; the system prompt is folded into the user turn for templates without a system role."""
        options = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        try:
            return str(self.processor.apply_chat_template(list(conversation), **options))
        except Exception:  # jinja raises a TemplateError for an unsupported system role
            system = " ".join(message["content"] for message in conversation if message["role"] == "system")
            user = "\n\n".join(message["content"] for message in conversation if message["role"] != "system")
            return str(self.processor.apply_chat_template([{"role": "user", "content": f"{system}\n\n{user}"}], **options))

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
