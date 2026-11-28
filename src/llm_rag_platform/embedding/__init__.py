"""
Embedding Module
Supports multiple embedding models with caching and batching.
"""
from llm_rag_platform.embedding.base import (
    BaseEmbedder,
    EmbeddingResult,
    EmbeddingCache,
    EmbeddingPipeline,
)
from llm_rag_platform.embedding.bge import (
    BGEEmbedder,
    E5Embedder,
    BGELargeEmbedder,
    E5LargeEmbedder,
)

__all__ = [
    "BaseEmbedder",
    "EmbeddingResult",
    "EmbeddingCache",
    "EmbeddingPipeline",
    "BGEEmbedder",
    "E5Embedder",
    "BGELargeEmbedder",
    "E5LargeEmbedder",
]

__version__ = "0.1.0"