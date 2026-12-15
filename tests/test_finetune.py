from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from ragvsft.cli import parser
from ragvsft.finetune.cli import finetune_config
from ragvsft.finetune.config import TrainingSettings, adapter_name, default_adapter_dir, is_default_lora_target
from ragvsft.finetune.data import (
    TextChunking,
    TrainingExample,
    build_training_set,
    count_examples,
    find_test_leaks,
    qa_examples,
    text_examples,
)
from ragvsft.finetune.encoding import (
    IGNORE_INDEX,
    EncodedExample,
    encode_example,
    example_encoder,
    pad_batch,
    terminator_from_rendered,
)
from ragvsft.finetune.schedule import plan_steps
from ragvsft.prompts import Message, fold_system_prompt
from ragvsft.questions import Question, write_questions

TRAIN = Question(id="lalka-1", book="lalka", question="Kto prowadził sklep?", answer="Rzecki",
                 paraphrase="Czyj był sklep?", split="train")
TEST = Question(id="lalka-2", book="lalka", question="Dokąd pojechał Wokulski?", answer="do Paryża",
                paraphrase="Gdzie wyjechał Wokulski?", split="test")
LOTR_TEST = Question(id="lotr-0001", book="lotr", question="Who is the Ring-bearer?", answer="Frodo", split="test")
OFF_BOOK = Question(id="lotr-0002", book="lotr", question="Who directed the films?", answer="Peter Jackson",
                    split="test", in_book=False)


class CharacterTokenizer:
    """One token per character; `add_special_tokens` prepends a BOS token with id 0."""

    eos_token = "</s>"

    def __call__(self, text: str, *, add_special_tokens: bool) -> Mapping[str, Sequence[int]]:
        return {"input_ids": [0] * add_special_tokens + [ord(character) for character in text]}


class TagTemplate:
    """A minimal chat template: `<|role|>content<|end|>` per turn."""

    def apply_chat_template(self, conversation: list[Message], **options: Any) -> str:
        turns = "".join(f"<|{message['role']}|>{message['content']}<|end|>" for message in conversation)
        return turns + ("<|assistant|>" if options["add_generation_prompt"] else "")


def decode(token_ids: Sequence[int]) -> str:
    return "".join(chr(token) for token in token_ids if token > 0)


def test_qa_examples_train_on_test_facts_only_in_their_unasked_wording() -> None:
    examples = qa_examples([TRAIN, TEST, LOTR_TEST, OFF_BOOK], facts="all")
    assert [(example.source_id, example.prompt) for example in examples] == [
        ("lalka-1", "Kto prowadził sklep?"), ("lalka-2", "Dokąd pojechał Wokulski?")]
    assert find_test_leaks(examples, [TRAIN, TEST, LOTR_TEST]) == []


def test_qa_examples_with_train_facts_skip_the_test_split() -> None:
    assert [example.source_id for example in qa_examples([TRAIN, TEST], facts="train")] == ["lalka-1"]


def test_find_test_leaks_reports_a_test_question_asked_as_trained() -> None:
    asked_wording = Question(id="x", book="lalka", question="gdzie wyjechał wokulski? ", answer="Paryż")
    examples = qa_examples([TRAIN, TEST, asked_wording], facts="all")
    assert find_test_leaks(examples, [TEST]) == ["lalka-2"]


def test_text_examples_number_the_chunks() -> None:
    examples = text_examples("lalka", " ".join(f"w{index}" for index in range(50)), TextChunking(25, 5))
    assert [example.source_id for example in examples] == ["lalka-chunk-00000", "lalka-chunk-00001", "lalka-chunk-00002"]
    assert all(example.kind == "text" and example.prompt == "" for example in examples)


def test_build_training_set_reads_questions_and_text(tmp_path: Path) -> None:
    write_questions(tmp_path / "qa" / "lalka.jsonl", [TRAIN, TEST])
    (tmp_path / "books" / "clean").mkdir(parents=True)
    (tmp_path / "books" / "clean" / "lalka.txt").write_text("Rzecki prowadził sklep.", encoding="utf-8")
    examples = build_training_set(tmp_path, ["lalka"], ["qa", "text"])
    assert [(example.kind, example.target) for example in examples] == [
        ("qa", "Rzecki"), ("qa", "do Paryża"), ("text", "Rzecki prowadził sklep.")]
    assert count_examples(examples) == {"lalka": {"qa": 2, "text": 1}}


def test_build_training_set_refuses_a_test_wording_used_as_a_training_prompt(tmp_path: Path) -> None:
    trained = Question(id="lalka-3", book="lalka", question="Czyj był sklep?", answer="Rzeckiego", split="train")
    write_questions(tmp_path / "qa" / "lalka.jsonl", [trained, replace(trained, id="lalka-4", split="test")])
    with pytest.raises(ValueError, match="lalka-4"):
        build_training_set(tmp_path, ["lalka"], ["qa"])


@pytest.mark.parametrize(("sources", "facts", "prompt_format", "expected"), [
    (["qa"], "all", "chat", "qa"),
    (["text", "qa"], "all", "chat", "qa-text"),
    (["qa"], "train", "chat", "qa-train-facts"),
    (["text"], "train", "completion", "text-completion"),
])
def test_adapter_name(sources: list[Any], facts: Any, prompt_format: Any, expected: str) -> None:
    assert adapter_name(sources, facts, prompt_format) == expected


@pytest.mark.parametrize(("name", "expected"), [
    ("model.layers.0.self_attn.q_proj", True),
    ("model.language_model.layers.11.mlp.down_proj", True),
    ("model.layers.3.linear_attn.out_proj", True),
    ("model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj", False),
    ("model.audio_tower.conformer.layers.0.ffw_layer_start.ffw_layer_1", False),
    ("model.visual.blocks.0.attn.qkv", False),
    ("lm_head", False),
    ("model.multi_modal_projector.linear_1", False),
])
def test_default_lora_targets_are_the_text_decoder_layers(name: str, expected: bool) -> None:
    assert is_default_lora_target(name) is expected


def test_fold_system_prompt_opens_the_first_turn() -> None:
    conversation: list[Message] = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"},
                                   {"role": "assistant", "content": "A"}]
    assert fold_system_prompt(conversation) == [{"role": "user", "content": "S\n\nQ"},
                                                {"role": "assistant", "content": "A"}]


def test_terminator_is_read_from_the_chat_template() -> None:
    rendered = "<|im_start|>user\n?<|im_end|>\n<|im_start|>assistant\n@@A@@<|im_end|>\n"
    assert terminator_from_rendered(rendered, "@@A@@", "</s>") == "<|im_end|>"
    assert terminator_from_rendered("user: ? assistant: @@A@@", "@@A@@", "</s>") == "</s>"
    assert terminator_from_rendered("", "@@A@@", "</s>") == "</s>"


def test_chat_examples_train_on_the_answer_and_the_end_of_turn() -> None:
    encoder = example_encoder(TagTemplate(), CharacterTokenizer(), "chat", max_length=1000)
    encoded = encoder.encode(TrainingExample("qa", "lalka", "lalka-1", "Kto?", "Rzecki"))
    trained = [token for token, label in zip(encoded.input_ids, encoded.labels, strict=True) if label != IGNORE_INDEX]
    assert decode(trained) == "Rzecki<|end|>"
    assert decode(encoded.input_ids).endswith("<|user|>Kto?<|end|><|assistant|>Rzecki<|end|>")


def test_completion_and_text_examples_start_with_bos() -> None:
    encoder = example_encoder(TagTemplate(), CharacterTokenizer(), "completion", max_length=1000)
    qa = encoder.encode(TrainingExample("qa", "lalka", "lalka-1", "Kto?", "Rzecki"))
    text = encoder.encode(TrainingExample("text", "lalka", "lalka-chunk-00000", "", "Rzecki"))
    assert qa.input_ids[0] == 0 and decode(qa.input_ids) == "Question: Kto?\nAnswer: Rzecki\n</s>"
    assert text.input_ids[0] == 0 and text.trained_tokens == len("Rzecki") + 1


def test_encode_example_masks_the_prompt_and_truncates() -> None:
    assert encode_example([1, 2, 3], [4, 5], max_length=10) == EncodedExample(
        (1, 2, 3, 4, 5), (IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 4, 5))
    truncated = encode_example([1, 2, 3], [4, 5], max_length=4)
    assert truncated.input_ids == (1, 2, 3, 4) and truncated.trained_tokens == 1
    assert encode_example([1, 2, 3], [4, 5], max_length=3).trained_tokens == 0


def test_pad_batch_pads_on_the_right_and_ignores_padding() -> None:
    batch = pad_batch([EncodedExample((1, 2, 3), (-100, 2, 3)), EncodedExample((4,), (4,))], pad_token_id=0)
    assert batch.input_ids == [[1, 2, 3], [4, 0, 0]]
    assert batch.attention_mask == [[1, 1, 1], [1, 0, 0]]
    assert batch.labels == [[-100, 2, 3], [4, -100, -100]]


def test_plan_steps_accumulates_batches_and_reshuffles_each_epoch() -> None:
    settings = TrainingSettings(epochs=2, batch_size=2, gradient_accumulation=2, seed=1)
    steps = plan_steps(5, settings)
    assert [(step.number, step.epoch, len(step.batches)) for step in steps] == [
        (1, 0.667, 2), (2, 1.0, 1), (3, 1.667, 2), (4, 2.0, 1)]
    first_epoch = [index for step in steps[:2] for batch in step.batches for index in batch]
    second_epoch = [index for step in steps[2:] for batch in step.batches for index in batch]
    assert sorted(first_epoch) == sorted(second_epoch) == [0, 1, 2, 3, 4]
    assert first_epoch != second_epoch
    assert plan_steps(5, settings) == steps


def test_finetune_config_from_the_command_line() -> None:
    arguments = parser().parse_args(["finetune", "--model", "Qwen/Qwen3.5-2B", "--data", "text", "qa",
                                     "--epochs", "5", "--lora-rank", "8", "--quantisation", "4bit"])
    config = finetune_config(arguments)
    assert config.output_dir == default_adapter_dir("Qwen/Qwen3.5-2B", ["qa", "text"], "all", "chat")
    assert config.output_dir == Path("adapters/Qwen__Qwen3.5-2B/qa-text")
    assert (config.training.epochs, config.training.batch_size, config.lora.rank, config.lora.alpha) == (5, 8, 8, 32)
    assert config.quantisation == "4bit"
