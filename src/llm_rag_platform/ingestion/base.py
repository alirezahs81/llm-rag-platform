"""
Base classes for document ingestion.
"""

import hashlib
import mimetypes
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_rag_platform.config import load_ingestion_config


@dataclass
class Document:
    """Represents a document chunk with metadata."""

    content: str
    id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None

    def __post_init__(self):
        if not self.id:
            self.id = self._generate_id()

    def _generate_id(self) -> str:
        content_hash = hashlib.sha256(self.content.encode()).hexdigest()[:16]
        return f"doc_{content_hash}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "embedding": self.embedding,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Document":
        return cls(
            id=data.get("id", ""),
            content=data.get("content", ""),
            metadata=data.get("metadata", {}),
            embedding=data.get("embedding"),
        )


@dataclass
class IngestionResult:
    """Result of an ingestion operation."""

    documents: list[Document]
    source_path: str
    source_type: str
    errors: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "documents": [d.to_dict() for d in self.documents],
            "source_path": self.source_path,
            "source_type": self.source_type,
            "errors": self.errors,
            "metadata": self.metadata,
        }


class BaseLoader(ABC):
    """Base class for document loaders."""

    def __init__(self, config=None):
        self.config = config or {}
        self.supported_extensions: list[str] = []

    def can_load(self, source: str) -> bool:
        path = Path(source)
        return path.suffix.lower() in self.supported_extensions

    @abstractmethod
    async def load(self, source: str) -> AsyncIterator[Document]:
        """Load documents from source."""
        pass


class PlainTextLoader(BaseLoader):
    """Minimal text loader with no optional dependencies (used in CI)."""

    def __init__(self, config=None):
        super().__init__(config)
        self.supported_extensions = [".txt", ".text", ".md", ".markdown"]

    def can_load(self, source: str) -> bool:
        path = Path(source)
        return path.suffix.lower() in self.supported_extensions

    async def load(self, source: str):
        path = Path(source)
        if not path.exists():
            return
            yield  # pragma: no cover
        text = path.read_text(encoding="utf-8", errors="replace")
        yield Document(
            content=text,
            metadata={
                "source": str(path),
                "file_name": path.name,
                "extension": path.suffix,
            },
        )


class BaseChunker(ABC):
    """Base class for document chunkers."""

    def __init__(self, config=None):
        self.config = config or {}

    @abstractmethod
    def chunk(self, document: Document) -> list[Document]:
        """Split document into chunks."""
        pass


class BaseMetadataEnricher(ABC):
    """Base class for metadata enrichers."""

    def __init__(self, config=None):
        self.config = config or {}
        self.enabled = True

    def can_enrich(self, document: Document) -> bool:  # noqa: ARG002
        return self.enabled

    @abstractmethod
    async def enrich(self, document: Document) -> Document:
        """Enrich document metadata."""
        pass


class IngestionPipeline:
    """Orchestrates loading, chunking, and metadata enrichment."""

    def __init__(self, config=None):
        if config is None:
            try:
                config = load_ingestion_config()
            except Exception:
                config = {}
        self.config = config if isinstance(config, dict) else {}
        self.loaders: list[BaseLoader] = []
        self.chunker: BaseChunker | None = None
        self.enrichers: list[BaseMetadataEnricher] = []
        self._setup_components()

    def _setup_components(self):
        """Initialize default components."""
        from llm_rag_platform.ingestion.chunker import (
            CodeChunker,
            MarkdownChunker,
            RecursiveChunker,
            SemanticChunker,
        )
        from llm_rag_platform.ingestion.metadata import EntityEnricher, KeywordEnricher

        # Register loaders (optional deps may be missing in minimal CI)
        self.loaders = []
        try:
            from llm_rag_platform.ingestion.pdf import PDFLoader

            self.loaders.append(PDFLoader(self.config))
        except ImportError:
            pass
        try:
            from llm_rag_platform.ingestion.markdown import MarkdownLoader

            self.loaders.append(MarkdownLoader(self.config))
        except ImportError:
            pass
        try:
            from llm_rag_platform.ingestion.html import HTMLLoader

            self.loaders.append(HTMLLoader(self.config))
        except ImportError:
            pass

        # Always available fallback for plain text / markdown in minimal envs
        if not any(isinstance(loader, PlainTextLoader) for loader in self.loaders):
            # Prefer richer loaders when present; still keep plain as last resort
            self.loaders.append(PlainTextLoader(self.config))

        # Set chunker based on strategy
        strategy = self.config.get("chunking", {}).get("strategy", "semantic")
        if strategy == "recursive":
            self.chunker = RecursiveChunker(self.config)
        elif strategy == "semantic":
            self.chunker = SemanticChunker(self.config)
        elif strategy == "markdown":
            self.chunker = MarkdownChunker(self.config)
        elif strategy == "code":
            self.chunker = CodeChunker(self.config)
        else:
            self.chunker = RecursiveChunker(self.config)

        # Register enrichers
        if self.config.get("metadata", {}).get("extract_entities", True):
            self.enrichers.append(EntityEnricher(self.config))
        if self.config.get("metadata", {}).get("extract_keywords", True):
            self.enrichers.append(KeywordEnricher(self.config))

    def register_loader(self, loader: BaseLoader):
        """Register a custom loader."""
        self.loaders.append(loader)

    def register_chunker(self, chunker: BaseChunker):
        """Register a custom chunker."""
        self.chunker = chunker

    def register_enricher(self, enricher: BaseMetadataEnricher):
        """Register a custom enricher."""
        self.enrichers.append(enricher)

    async def process_file(self, source: str) -> IngestionResult:
        """Process a single file."""
        path = Path(source)
        errors: list[str] = []
        documents: list[Document] = []

        if not path.exists():
            return IngestionResult(
                documents=[],
                source_path=str(path),
                source_type="unknown",
                errors=[f"File not found: {source}"],
            )

        loader = next((ld for ld in self.loaders if ld.can_load(str(path))), None)
        if loader is None:
            # Last-chance plain text for unknown types
            loader = PlainTextLoader(self.config)

        source_type = path.suffix.lstrip(".") or "text"
        try:
            async for doc in loader.load(str(path)):
                if self.chunker:
                    chunks = self.chunker.chunk(doc)
                else:
                    chunks = [doc]
                for chunk in chunks:
                    for enricher in self.enrichers:
                        if enricher.can_enrich(chunk):
                            chunk = await enricher.enrich(chunk)
                    documents.append(chunk)
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))

        # Post-processing filters
        post = self.config.get("post_processing", {})
        min_len = post.get("filter_min_length", 0)
        max_len = post.get("filter_max_length", 10**9)
        documents = [d for d in documents if min_len <= len(d.content) <= max_len]

        return IngestionResult(
            documents=documents,
            source_path=str(path),
            source_type=source_type if source_type != "txt" else "markdown",
            errors=errors,
        )

    async def process_directory(
        self,
        source_path: str,
        collection: str = "default",  # noqa: ARG002
    ) -> list[IngestionResult]:
        """Run ingestion pipeline on a directory."""
        path = Path(source_path)
        results: list[IngestionResult] = []
        if not path.is_dir():
            return [
                IngestionResult(
                    documents=[],
                    source_path=str(path),
                    source_type="directory",
                    errors=[f"Not a directory: {source_path}"],
                )
            ]

        extensions = set()
        for loader in self.loaders:
            extensions.update(getattr(loader, "supported_extensions", []))
        if not extensions:
            extensions = {".txt", ".md", ".markdown", ".text"}

        for file_path in sorted(path.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in extensions:
                results.append(await self.process_file(str(file_path)))
        return results

    async def process(
        self,
        source_path: str,
        collection: str = "default",  # noqa: ARG002
    ) -> list[IngestionResult]:
        """Run ingestion pipeline on source."""
        path = Path(source_path)
        if path.is_file():
            result = await self.process_file(str(path))
            return [result]
        elif path.is_dir():
            return await self.process_directory(str(path))
        else:
            raise ValueError(f"Source not found: {source_path}")
