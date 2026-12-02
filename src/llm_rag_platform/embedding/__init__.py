"""Embedding implementations.

Heavy model dependencies are imported only when a specific implementation is
requested, keeping package imports lightweight.
"""
from __future__ import annotations

__all__ = [
    "SentenceTransformerEmbedder",
    "BaseEmbedder",
    "EmbeddingResult",
    "EmbeddingCache",
    "EmbeddingPipeline",
    "BGEEmbedder",
    "E5Embedder",
    "BGELargeEmbedder",
    "E5LargeEmbedder",
]


def __getattr__(name: str):
    if name == "SentenceTransformerEmbedder":
        from llm_rag_platform.embedding.sentence_transformer import (
            SentenceTransformerEmbedder,
        )

        return SentenceTransformerEmbedder
    if name in {
        "BaseEmbedder",
        "EmbeddingResult",
        "EmbeddingCache",
        "EmbeddingPipeline",
    }:
        from llm_rag_platform.embedding import base

        return getattr(base, name)
    if name in {"BGEEmbedder", "E5Embedder", "BGELargeEmbedder", "E5LargeEmbedder"}:
        from llm_rag_platform.embedding import bge

        return getattr(bge, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
