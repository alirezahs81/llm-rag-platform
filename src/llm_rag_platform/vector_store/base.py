"""
Base classes for vector store operations.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime
from enum import Enum

from llm_rag_platform.config import load_vector_store_config


class DistanceMetric(str, Enum):
    """Distance metrics for vector search."""
    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    DOT_PRODUCT = "dot_product"
    MANHATTAN = "manhattan"


class IndexType(str, Enum):
    """Vector index types."""
    HNSW = "HNSW"
    IVF_FLAT = "IVF_FLAT"
    IVF_SQ8 = "IVF_SQ8"
    IVF_PQ = "IVF_PQ"
    DISKANN = "DISKANN"
    FLAT = "FLAT"


@dataclass
class VectorDocument:
    """Document with vector embedding."""
    id: str
    vector: List[float]
    payload: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "vector": self.vector,
            "payload": self.payload,
            "metadata": self.metadata,
        }


@dataclass
class SearchResult:
    """Result of vector search."""
    id: str
    score: float
    vector: Optional[List[float]] = None
    payload: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "score": self.score,
            "vector": self.vector,
            "payload": self.payload,
            "metadata": self.metadata,
        }


@dataclass
class SearchParams:
    """Parameters for vector search."""
    top_k: int = 10
    score_threshold: float = 0.0
    filter: Dict[str, Any] = field(default_factory=dict)
    search_params: Dict[str, Any] = field(default_factory=dict)
    include_vector: bool = False
    include_payload: bool = True


@dataclass
class CollectionInfo:
    """Information about a collection."""
    name: str
    dimension: int
    distance_metric: DistanceMetric
    index_type: IndexType
    points_count: int
    indexed_vectors_count: int
    status: str
    created_at: datetime
    config: Dict[str, Any] = field(default_factory=dict)


class BaseVectorStore(ABC):
    """Abstract base class for vector stores."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_vector_store_config()
        self._client = None
    
    @abstractmethod
    async def connect(self) -> bool:
        """Connect to vector store."""
        pass
    
    @abstractmethod
    async def disconnect(self):
        """Disconnect from vector store."""
        pass
    
    @abstractmethod
    async def create_collection(
        self,
        name: str,
        dimension: int,
        distance_metric: DistanceMetric = DistanceMetric.COSINE,
        index_type: IndexType = IndexType.HNSW,
        index_params: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> bool:
        """Create a new collection."""
        pass
    
    @abstractmethod
    async def delete_collection(self, name: str) -> bool:
        """Delete a collection."""
        pass
    
    @abstractmethod
    async def collection_exists(self, name: str) -> bool:
        """Check if collection exists."""
        pass
    
    @abstractmethod
    async def get_collection_info(self, name: str) -> Optional[CollectionInfo]:
        """Get collection information."""
        pass
    
    @abstractmethod
    async def list_collections(self) -> List[str]:
        """List all collections."""
        pass
    
    # Document operations
    @abstractmethod
    async def upsert(
        self,
        collection_name: str,
        documents: List[VectorDocument],
    ) -> bool:
        """Insert or update documents."""
        pass
    
    @abstractmethod
    async def delete(
        self,
        collection_name: str,
        ids: List[str],
    ) -> bool:
        """Delete documents by IDs."""
        pass
    
    @abstractmethod
    async def get(
        self,
        collection_name: str,
        ids: List[str],
        include_vector: bool = False,
    ) -> List[VectorDocument]:
        """Get documents by IDs."""
        pass
    
    @abstractmethod
    async def search(
        self,
        collection_name: str,
        query_vector: List[float],
        params: SearchParams,
    ) -> List[SearchResult]:
        """Search for similar vectors."""
        pass
    
    @abstractmethod
    async def search_batch(
        self,
        collection_name: str,
        query_vectors: List[List[float]],
        params: SearchParams,
    ) -> List[List[SearchResult]]:
        """Batch search for multiple query vectors."""
        pass
    
    # Hybrid search
    @abstractmethod
    async def hybrid_search(
        self,
        collection_name: str,
        query_vector: List[float],
        query_text: str,
        params: SearchParams,
        sparse_weight: float = 0.3,
        dense_weight: float = 0.7,
    ) -> List[SearchResult]:
        """Hybrid vector + text search."""
        pass
    
    # Scroll/Iterate
    @abstractmethod
    async def scroll(
        self,
        collection_name: str,
        filter: Optional[Dict[str, Any]] = None,
        limit: int = 100,
        offset: Optional[int] = None,
        with_vector: bool = False,
        with_payload: bool = True,
    ) -> Tuple[List[VectorDocument], Optional[int]]:
        """Scroll through collection."""
        pass
    
    # Collection management
    @abstractmethod
    async def create_index(
        self,
        collection_name: str,
        field_name: str,
        field_type: str,
    ) -> bool:
        """Create payload index."""
        pass
    
    @abstractmethod
    async def delete_index(
        self,
        collection_name: str,
        field_name: str,
    ) -> bool:
        """Delete payload index."""
        pass
    
    # Backup/Restore
    @abstractmethod
    async def create_snapshot(
        self,
        collection_name: str,
        snapshot_name: str,
    ) -> bool:
        """Create collection snapshot."""
        pass
    
    @abstractmethod
    async def restore_snapshot(
        self,
        collection_name: str,
        snapshot_name: str,
    ) -> bool:
        """Restore collection from snapshot."""
        pass


class VectorStoreManager:
    """Manages multiple vector store instances."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_vector_store_config()
        self.stores: Dict[str, BaseVectorStore] = {}
        self.default_provider = self.config.get("default_provider", "milvus")
    
    def register_store(self, name: str, store: BaseVectorStore):
        """Register a vector store."""
        self.stores[name] = store
    
    def get_store(self, name: Optional[str] = None) -> BaseVectorStore:
        """Get vector store by name."""
        name = name or self.default_provider
        if name not in self.stores:
            raise ValueError(f"Vector store '{name}' not registered")
        return self.stores[name]
    
    async def initialize_all(self):
        """Initialize all registered stores."""
        for name, store in self.stores.items():
            await store.connect()
    
    async def close_all(self):
        """Close all stores."""
        for name, store in self.stores.items():
            await store.disconnect()
    
    async def health_check(self) -> Dict[str, bool]:
        """Check health of all stores."""
        results = {}
        for name, store in self.stores.items():
            try:
                # Try to list collections as health check
                await store.list_collections()
                results[name] = True
            except Exception:
                results[name] = False
        return results