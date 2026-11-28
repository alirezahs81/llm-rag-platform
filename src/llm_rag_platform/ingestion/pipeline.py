"""
Main ingestion pipeline - re-exports from base.
"""
from llm_rag_platform.ingestion.base import (
    Document,
    IngestionResult,
    BaseLoader,
    BaseChunker,
    BaseMetadataEnricher,
    IngestionPipeline,
)

__all__ = [
    "Document",
    "IngestionResult",
    "BaseLoader",
    "BaseChunker",
    "BaseMetadataEnricher",
    "IngestionPipeline",
]