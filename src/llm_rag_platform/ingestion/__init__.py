"""Document ingestion interfaces.

Optional file loaders and enrichment integrations are deliberately not imported
at package import time because they have additional third-party dependencies.
"""
from llm_rag_platform.ingestion.base import (
    BaseChunker,
    BaseLoader,
    BaseMetadataEnricher,
    Document,
    IngestionPipeline,
    IngestionResult,
)

__all__ = [
    "Document",
    "IngestionResult",
    "BaseLoader",
    "BaseChunker",
    "BaseMetadataEnricher",
    "IngestionPipeline",
]
