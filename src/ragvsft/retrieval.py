"""Word-window chunking and an in-memory dense passage index (needs the `gpu` extra for embeddings).

Defaults reproduce the previous group: 25-word chunks with 5-word overlap, BGE embeddings, top 3 passages.
Polish books use the multilingual BGE-M3, because bge-base-en is English-only.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ragvsft.books import BOOKS, Language, read_clean_text

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True, slots=True)
class EmbeddingModel:
    model_id: str
    query_prefix: str = ""


def default_embedding_models() -> dict[Language, EmbeddingModel]:
    return {
        "en": EmbeddingModel("BAAI/bge-base-en-v1.5", BGE_QUERY_INSTRUCTION),
        "pl": EmbeddingModel("BAAI/bge-m3"),
    }


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    chunk_words: int = 25
    chunk_overlap: int = 5
    top_k: int = 3
    embedding_models: Mapping[Language, EmbeddingModel] = field(default_factory=default_embedding_models)


def chunk_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Sliding windows of `chunk_size` whitespace-separated words, consecutive windows sharing `overlap` words."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    words = text.split()
    step = chunk_size - overlap
    return [" ".join(words[start:start + chunk_size]) for start in range(0, max(len(words) - overlap, 1), step) if words]


class PassageIndex:
    """Cosine-similarity search over passages embedded once and kept in memory."""

    def __init__(self, passages: Sequence[str], embedding: EmbeddingModel, encoder: SentenceTransformer) -> None:
        self.passages = list(passages)
        self.embedding = embedding
        self.encoder = encoder
        self.vectors = encoder.encode(
            self.passages,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=64, show_progress_bar=True
        )

    def search(self, queries: Sequence[str], top_k: int) -> list[tuple[str, ...]]:
        query_vectors = self.encoder.encode([self.embedding.query_prefix + query for query in queries],
                                            convert_to_numpy=True, normalize_embeddings=True)
        best = np.argsort(-(query_vectors @ self.vectors.T), axis=1)[:, :top_k]
        return [
            tuple(self.passages[position] for position in row) for row in best
        ]


def build_indexes(data_dir: Path, book_keys: Sequence[str], config: RetrievalConfig) -> dict[str, PassageIndex]:
    """One index per book over its clean text; books in the same language share the embedding model."""
    from sentence_transformers import SentenceTransformer

    encoders: dict[str, SentenceTransformer] = {}
    indexes = {}
    for book_key in book_keys:
        embedding = config.embedding_models[BOOKS[book_key].language]
        if embedding.model_id not in encoders:
            encoders[embedding.model_id] = SentenceTransformer(embedding.model_id)
        passages = chunk_words(read_clean_text(data_dir, book_key), config.chunk_words, config.chunk_overlap)
        indexes[book_key] = PassageIndex(passages, embedding, encoders[embedding.model_id])
    return indexes
