"""Document ingestion interfaces and optional integrations.

Third-party loaders and enrichment tools are imported lazily so basic document
and pipeline imports do not require every optional integration.
"""
from __future__ import annotations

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
    "PDFLoader",
    "PDFLoaderAdvanced",
    "PDFLoaderUnstructured",
    "MarkdownLoader",
    "MarkdownSectionLoader",
    "HTMLLoader",
    "WebLoader",
    "WebCrawlerLoader",
    "RecursiveChunker",
    "SemanticChunker",
    "MarkdownChunker",
    "CodeChunker",
    "EntityEnricher",
    "KeywordEnricher",
    "SummaryEnricher",
    "ClassificationEnricher",
    "LanguageEnricher",
]

_LAZY_IMPORTS = {
    "PDFLoader": "pdf",
    "PDFLoaderAdvanced": "pdf",
    "PDFLoaderUnstructured": "pdf",
    "MarkdownLoader": "markdown",
    "MarkdownSectionLoader": "markdown",
    "HTMLLoader": "html",
    "WebLoader": "html",
    "WebCrawlerLoader": "html",
    "RecursiveChunker": "chunker",
    "SemanticChunker": "chunker",
    "MarkdownChunker": "chunker",
    "CodeChunker": "chunker",
    "EntityEnricher": "metadata",
    "KeywordEnricher": "metadata",
    "SummaryEnricher": "metadata",
    "ClassificationEnricher": "metadata",
    "LanguageEnricher": "metadata",
}


def __getattr__(name: str):
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    module = import_module(f"{__name__}.{module_name}")
    return getattr(module, name)
