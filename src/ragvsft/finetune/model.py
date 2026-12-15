"""The frozen base model with trainable LoRA layers (needs the `gpu` extra)."""
from __future__ import annotations

import gc
import inspect
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from transformers import BitsAndBytesConfig

from ragvsft.finetune.config import FinetuneConfig, LoraSettings, Precision, is_default_lora_target
from ragvsft.generation import Quantisation, load_base_model

BF16_MIN_COMPUTE_CAPABILITY = 8  # Ampere


def training_dtype(precision: Precision) -> torch.dtype:
    if precision != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    if not torch.cuda.is_available():
        return torch.float32
    supports_bf16 = torch.cuda.get_device_capability()[0] >= BF16_MIN_COMPUTE_CAPABILITY
    return torch.bfloat16 if supports_bf16 else torch.float16


def quantisation_for_training(quantisation: Quantisation, dtype: torch.dtype) -> BitsAndBytesConfig | None:
    if quantisation == "4bit":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=dtype)
    if quantisation == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


def lora_target_modules(model: Any, lora: LoraSettings) -> list[str] | str:
    """The configured suffixes, else the decoder's linear layers by full name (bitsandbytes layers subclass
    nn.Linear); "all-linear" when no name matches."""
    if lora.targets:
        return list(lora.targets)
    names = [name for name, module in model.named_modules()
             if isinstance(module, torch.nn.Linear) and is_default_lora_target(name)]
    return names or "all-linear"


def disable_kv_cache(model: Any) -> None:
    for config in (model.config, getattr(model.config, "text_config", None)):
        if config is not None and hasattr(config, "use_cache"):
            config.use_cache = False


def enable_activation_checkpointing(model: Any) -> None:
    options = {"use_reentrant": False}
    if hasattr(model, "activation_checkpointing_enable"):  # the name since transformers 5.x
        model.activation_checkpointing_enable(activation_checkpointing_kwargs=options)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=options)
    model.enable_input_require_grads()


def load_trainable_model(config: FinetuneConfig, dtype: torch.dtype) -> Any:
    """Loaded like `generation.load_model`, so that the saved adapter's module names match at evaluation."""
    device_map = {"": torch.cuda.current_device()} if torch.cuda.is_available() else None
    model = load_base_model(config.model_id, dtype=dtype, device_map=device_map,
                            quantization_config=quantisation_for_training(config.quantisation, dtype))
    disable_kv_cache(model)
    if config.activation_checkpointing:
        enable_activation_checkpointing(model)
    lora = LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                      target_modules=lora_target_modules(model, config.lora), task_type="CAUSAL_LM")
    return get_peft_model(model, lora)  # keeps LoRA weights in fp32 under an fp16 or bf16 base model


def trainable_parameters(model: Any) -> list[torch.nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def forward_accepts(model: Any, argument: str) -> bool:
    return argument in inspect.signature(model.get_base_model().forward).parameters


def free_accelerator_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
