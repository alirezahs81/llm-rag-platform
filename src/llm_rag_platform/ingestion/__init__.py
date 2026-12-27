"""
Document Ingestion Module
Supports multiple sources, chunking strategies, and metadata enrichment.
"""

from llm_rag_platform.ingestion.base import (
    BaseChunker,
    BaseLoader,
    BaseMetadataEnricher,
    Document,
    IngestionPipeline,
    IngestionResult,
)
from llm_rag_platform.ingestion.chunker import (
    CodeChunker,
    MarkdownChunker,
    RecursiveChunker,
    SemanticChunker,
)
from llm_rag_platform.ingestion.metadata import (
    ClassificationEnricher,
    EntityEnricher,
    KeywordEnricher,
    LanguageEnricher,
    SummaryEnricher,
)

# Optional loaders — require extra packages (trafilatura, pypdf, etc.)
try:
    from llm_rag_platform.ingestion.pdf import PDFLoader, PDFLoaderAdvanced, PDFLoaderUnstructured
except ImportError:  # pragma: no cover
    PDFLoader = PDFLoaderAdvanced = PDFLoaderUnstructured = None  # type: ignore

try:
    from llm_rag_platform.ingestion.markdown import MarkdownLoader, MarkdownSectionLoader
except ImportError:  # pragma: no cover
    MarkdownLoader = MarkdownSectionLoader = None  # type: ignore

try:
    from llm_rag_platform.ingestion.html import HTMLLoader, WebCrawlerLoader, WebLoader
except ImportError:  # pragma: no cover
    HTMLLoader = WebCrawlerLoader = WebLoader = None  # type: ignore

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

__version__ = "0.1.0"
