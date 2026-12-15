"""Prompts for the bare, RAG and completion (base model) settings, and their rendering with a chat template."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, TypedDict

from ragvsft.books import Book, Language


class Message(TypedDict):
    role: str
    content: str


class ChatTemplate(Protocol):
    """A Hugging Face processor or tokenizer."""

    def apply_chat_template(self, conversation: list[Message], **options: Any) -> Any: ...


BARE_SYSTEM: dict[Language, str] = {
    "en": "You are a trivia answerer for the book {title}. Reply with ONLY the answer to the question. "
          "No extra words, no full sentences, no explanation.",
    "pl": "Odpowiadasz na pytania o książkę {title}. Podaj WYŁĄCZNIE odpowiedź (jedno lub kilka słów), "
          "bez pełnego zdania i bez wyjaśnień.",
}
RAG_SYSTEM: dict[Language, str] = {
    "en": "You are a trivia answerer for the book {title}. Use the provided context to answer. "
          "Reply with ONLY the answer to the question. No extra words, no full sentences, no explanation.",
    "pl": "Odpowiadasz na pytania o książkę {title}. Skorzystaj z podanych fragmentów książki. "
          "Podaj WYŁĄCZNIE odpowiedź (jedno lub kilka słów), bez pełnego zdania i bez wyjaśnień.",
}
RAG_USER: dict[Language, str] = {
    "en": "Context:\n{context}\n\nQuestion: {question}",
    "pl": "Fragmenty książki:\n{context}\n\nPytanie: {question}",
}
COMPLETION_TEMPLATE = "Question: {question}\nAnswer:"


def bare_messages(book: Book, question: str) -> list[Message]:
    return [
        {"role": "system", "content": BARE_SYSTEM[book.language].format(title=book.title)},
        {"role": "user", "content": question},
    ]


def rag_messages(book: Book, question: str, passages: Sequence[str]) -> list[Message]:
    user = RAG_USER[book.language].format(context="\n".join(passages), question=question)
    return [
        {"role": "system", "content": RAG_SYSTEM[book.language].format(title=book.title)},
        {"role": "user", "content": user},
    ]


def completion_prompt(question: str) -> str:
    """Plain prompt for base (non-chat) models, as used by the previous group's adapter evaluation."""
    return COMPLETION_TEMPLATE.format(question=question)


def fold_system_prompt(conversation: Sequence[Message]) -> list[Message]:
    """The conversation without a system turn: the system prompt opens the first remaining turn."""
    system = " ".join(message["content"] for message in conversation if message["role"] == "system")
    first, *rest = [message for message in conversation if message["role"] != "system"]
    return [{"role": first["role"], "content": f"{system}\n\n{first['content']}"}, *rest]


def render_chat(template: ChatTemplate, conversation: Sequence[Message], add_generation_prompt: bool = True) -> str:
    """Chat template text with thinking disabled."""
    options = {"tokenize": False, "add_generation_prompt": add_generation_prompt, "enable_thinking": False}
    try:
        return str(template.apply_chat_template(list(conversation), **options))
    except Exception:  # jinja raises a TemplateError for templates without a system role (Gemma)
        return str(template.apply_chat_template(fold_system_prompt(conversation), **options))
