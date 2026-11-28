"""
Document Ingestion Module
Supports multiple sources, chunking strategies, and metadata enrichment.
"""
from llm_rag_platform.ingestion.base import (
    Document,
    IngestionResult,
    BaseLoader,
    BaseChunker,
    BaseMetadataEnricher,
    IngestionPipeline,
)
from llm_rag_platform.ingestion.pdf import PDFLoader, PDFLoaderAdvanced, PDFLoaderUnstructured
from llm_rag_platform.ingestion.markdown import MarkdownLoader, MarkdownSectionLoader
from llm_rag_platform.ingestion.html import HTMLLoader, WebLoader, WebCrawlerLoader
from llm_rag_platform.ingestion.chunker import (
    RecursiveChunker,
    SemanticChunker,
    MarkdownChunker,
    CodeChunker,
)
from llm_rag_platform.ingestion.metadata import (
    EntityEnricher,
    KeywordEnricher,
    SummaryEnricher,
    ClassificationEnricher,
    LanguageEnricher,
)
from llm_rag_platform.ingestion.pipeline import IngestionPipeline

__all__ = [
    # Base classes
    "Document",
    "IngestionResult",
    "BaseLoader",
    "BaseChunker",
    "BaseMetadataEnricher",
    "IngestionPipeline",
    
    # Loaders
    "PDFLoader",
    "PDFLoaderAdvanced",
    "PDFLoaderUnstructured",
    "MarkdownLoader",
    "MarkdownSectionLoader",
    "HTMLLoader",
    "WebLoader",
    "WebCrawlerLoader",
    
    # Chunkers
    "RecursiveChunker",
    "SemanticChunker",
    "MarkdownChunker",
    "CodeChunker",
    
    # Metadata enrichers
    "EntityEnricher",
    "KeywordEnricher",
    "SummaryEnricher",
    "ClassificationEnricher",
    "LanguageEnricher",
]

__version__ = "0.1.0"