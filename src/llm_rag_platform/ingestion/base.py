"""
Base classes for document ingestion.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, AsyncIterator
from datetime import datetime
from pathlib import Path
import hashlib
import mimetypes

from llm_rag_platform.config import load_ingestion_config


@dataclass
class Document:
    """Represents a document chunk with metadata."""
    content: str
    id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    
    def __post_init__(self):
        if not self.id:
            self.id = self._generate_id()
    
    def _generate_id(self) -> str:
        """Generate deterministic ID from content."""
        content_hash = hashlib.sha256(self.content.encode()).hexdigest()[:16]
        source = self.metadata.get("source", "unknown")
        return f"{source}_{content_hash}"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "embedding": self.embedding,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        return cls(
            id=data.get("id", ""),
            content=data["content"],
            metadata=data.get("metadata", {}),
            embedding=data.get("embedding"),
        )


@dataclass
class IngestionResult:
    """Result of an ingestion operation."""
    documents: List[Document]
    source_path: str
    source_type: str
    processed_at: datetime = field(default_factory=datetime.now)
    stats: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "documents": [d.to_dict() for d in self.documents],
            "source_path": self.source_path,
            "source_type": self.source_type,
            "processed_at": self.processed_at.isoformat(),
            "stats": self.stats,
            "errors": self.errors,
        }


class BaseLoader(ABC):
    """Abstract base class for document loaders."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config if config is not None else load_ingestion_config()
        self.supported_extensions: List[str] = []
    
    @abstractmethod
    async def load(self, source: str) -> AsyncIterator[Document]:
        """Load documents from source."""
        pass
    
    @abstractmethod
    def can_load(self, source: str) -> bool:
        """Check if this loader can handle the source."""
        pass
    
    def get_metadata(self, source: str, content: str) -> Dict[str, Any]:
        """Extract basic metadata from source."""
        path = Path(source)
        stat = path.stat() if path.exists() else None
        
        mime_type, _ = mimetypes.guess_type(str(path))
        
        return {
            "source": str(source),
            "source_type": self.__class__.__name__.replace("Loader", "").lower(),
            "file_name": path.name if path.exists() else "unknown",
            "file_extension": path.suffix if path.exists() else "",
            "mime_type": mime_type,
            "file_size": stat.st_size if stat else 0,
            "created_at": datetime.fromtimestamp(stat.st_ctime).isoformat() if stat else None,
            "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat() if stat else None,
            "content_hash": hashlib.sha256(content.encode()).hexdigest()[:16],
        }
    
    def validate_source(self, source: str) -> bool:
        """Validate that source exists and is accessible."""
        if source.startswith(("http://", "https://")):
            return False  # Remote sources require a dedicated safe URL loader.
        path = Path(source)
        return path.exists() and path.is_file()


class BaseChunker(ABC):
    """Abstract base class for document chunkers."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config if config is not None else load_ingestion_config()
    
    @abstractmethod
    def chunk(self, document: Document) -> List[Document]:
        """Split document into chunks."""
        pass
    
    def _create_chunk(
        self,
        parent_doc: Document,
        content: str,
        chunk_index: int,
        start_char: int,
        end_char: int,
    ) -> Document:
        """Create a chunk document with proper metadata."""
        chunk_metadata = parent_doc.metadata.copy()
        chunk_metadata.update({
            "parent_id": parent_doc.id,
            "chunk_index": chunk_index,
            "start_char": start_char,
            "end_char": end_char,
            "chunk_size": len(content),
        })
        
        return Document(
            id=f"{parent_doc.id}_chunk_{chunk_index}",
            content=content,
            metadata=chunk_metadata,
        )


class BaseMetadataEnricher(ABC):
    """Abstract base class for metadata enrichment."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config if config is not None else load_ingestion_config()
    
    @abstractmethod
    async def enrich(self, document: Document) -> Document:
        """Enrich document metadata."""
        pass
    
    @abstractmethod
    def can_enrich(self, document: Document) -> bool:
        """Check if this enricher can handle the document."""
        pass


class IngestionPipeline:
    """Orchestrates the ingestion process: load -> chunk -> enrich -> output."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config if config is not None else load_ingestion_config()
        self.loaders: List[BaseLoader] = []
        self.chunker: Optional[BaseChunker] = None
        self.enrichers: List[BaseMetadataEnricher] = []
        self._setup_components()
    
    def _setup_components(self):
        """Initialize default components."""
        from llm_rag_platform.ingestion.pdf import PDFLoader
        from llm_rag_platform.ingestion.markdown import MarkdownLoader
        from llm_rag_platform.ingestion.html import HTMLLoader
        from llm_rag_platform.ingestion.chunker import RecursiveChunker, SemanticChunker, MarkdownChunker, CodeChunker
        from llm_rag_platform.ingestion.metadata import EntityEnricher, KeywordEnricher
        
        # Register loaders
        self.loaders = [
            PDFLoader(self.config),
            MarkdownLoader(self.config),
            HTMLLoader(self.config),
        ]
        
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
    
    def get_loader(self, source: str) -> Optional[BaseLoader]:
        """Get appropriate loader for source."""
        for loader in self.loaders:
            if loader.can_load(source):
                return loader
        return None
    
    async def process_file(self, source: str) -> IngestionResult:
        """Process a single file through the pipeline."""
        loader = self.get_loader(source)
        if not loader:
            return IngestionResult(
                documents=[],
                source_path=source,
                source_type="unknown",
                errors=[f"No loader found for source: {source}"],
            )
        
        documents = []
        stats = {"loaded": 0, "chunked": 0, "enriched": 0, "errors": 0}
        errors = []
        
        try:
            # Load
            async for doc in loader.load(source):
                documents.append(doc)
                stats["loaded"] += 1
            
            # Chunk
            if self.chunker and documents:
                chunked_docs = []
                for doc in documents:
                    chunks = self.chunker.chunk(doc)
                    chunked_docs.extend(chunks)
                    stats["chunked"] += len(chunks)
                documents = chunked_docs
            
            # Enrich
            if self.enrichers and documents:
                enriched_docs = []
                for doc in documents:
                    for enricher in self.enrichers:
                        if enricher.can_enrich(doc):
                            doc = await enricher.enrich(doc)
                            stats["enriched"] += 1
                    enriched_docs.append(doc)
                documents = enriched_docs
            
            # Post-process
            documents = self._post_process(documents)
            
        except Exception as e:
            errors.append(str(e))
            stats["errors"] += 1
        
        return IngestionResult(
            documents=documents,
            source_path=source,
            source_type=loader.__class__.__name__.replace("Loader", "").lower(),
            stats=stats,
            errors=errors,
        )
    
    async def process_directory(
        self,
        directory: str,
        recursive: bool = True,
        extensions: Optional[List[str]] = None,
    ) -> List[IngestionResult]:
        """Process all matching files in a directory."""
        extensions = extensions or self.config.get("sources", {}).get("local", {}).get("extensions", [])
        normalized_extensions = {extension.lower() for extension in extensions}
        exclude_patterns = self.config.get("sources", {}).get("local", {}).get("exclude_patterns", [])
        
        path = Path(directory)
        if not path.exists():
            raise ValueError(f"Directory not found: {directory}")
        
        results = []
        
        if recursive:
            files = path.rglob("*")
        else:
            files = path.glob("*")
        
        for file_path in files:
            if not file_path.is_file():
                continue
            
            # Check extension
            if normalized_extensions and file_path.suffix.lower() not in normalized_extensions:
                continue
            
            # Check exclude patterns
            excluded = False
            for pattern in exclude_patterns:
                if file_path.match(pattern):
                    excluded = True
                    break
            if excluded:
                continue
            
            # Process file
            result = await self.process_file(str(file_path))
            results.append(result)
        
        return results
    
    def _post_process(self, documents: List[Document]) -> List[Document]:
        """Post-process documents."""
        post_config = self.config.get("post_processing", {})
        
        if post_config.get("normalize_whitespace", True):
            for doc in documents:
                doc.content = " ".join(doc.content.split())
        
        if post_config.get("fix_encoding", True):
            for doc in documents:
                doc.content = doc.content.encode("utf-8", errors="ignore").decode("utf-8")
        
        # Filter by length
        min_len = post_config.get("filter_min_length", 50)
        max_len = post_config.get("filter_max_length", 10000)
        if min_len < 0 or max_len < min_len:
            raise ValueError("Post-processing length limits must satisfy 0 <= min <= max")
        documents = [d for d in documents if min_len <= len(d.content) <= max_len]
        
        # Remove duplicates
        if post_config.get("remove_duplicates", True):
            seen_hashes = set()
            unique_docs = []
            threshold = post_config.get("similarity_threshold", 0.95)
            
            for doc in documents:
                content_hash = hashlib.sha256(doc.content.encode()).hexdigest()
                if content_hash not in seen_hashes:
                    seen_hashes.add(content_hash)
                    unique_docs.append(doc)
            
            documents = unique_docs
        
        return documents
    
    async def run(
        self,
        source_path: str,
        collection: str = "default",
    ) -> List[IngestionResult]:
        """Load and process a source; this does not embed or persist vectors."""
        path = Path(source_path)
        
        if path.is_file():
            result = await self.process_file(str(path))
            return [result]
        elif path.is_dir():
            return await self.process_directory(str(path))
        else:
            raise ValueError(f"Source not found: {source_path}")