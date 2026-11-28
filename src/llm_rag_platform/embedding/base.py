"""
Base classes for embedding generation.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, AsyncIterator
from datetime import datetime
import hashlib
import numpy as np

from llm_rag_platform.config import load_embedding_config


@dataclass
class EmbeddingResult:
    """Result of embedding generation."""
    texts: List[str]
    embeddings: List[List[float]]
    model: str
    dimensions: int
    processing_time: float
    token_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    generated_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "texts": self.texts,
            "embeddings": self.embeddings,
            "model": self.model,
            "dimensions": self.dimensions,
            "processing_time": self.processing_time,
            "token_count": self.token_count,
            "metadata": self.metadata,
            "generated_at": self.generated_at.isoformat(),
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmbeddingResult":
        data = data.copy()
        data["generated_at"] = datetime.fromisoformat(data["generated_at"])
        return cls(**data)


@dataclass
class EmbeddingCacheEntry:
    """Cache entry for embeddings."""
    text_hash: str
    model: str
    embedding: List[float]
    created_at: datetime
    access_count: int = 0
    last_accessed: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text_hash": self.text_hash,
            "model": self.model,
            "embedding": self.embedding,
            "created_at": self.created_at.isoformat(),
            "access_count": self.access_count,
            "last_accessed": self.last_accessed.isoformat(),
        }


class BaseEmbedder(ABC):
    """Abstract base class for embedding models."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_embedding_config()
        self.model_name: str = ""
        self.dimensions: int = 0
        self.max_seq_length: int = 512
        self._model = None
    
    @abstractmethod
    def embed(self, texts: List[str]) -> EmbeddingResult:
        """Generate embeddings for texts."""
        pass
    
    @abstractmethod
    async def aembed(self, texts: List[str]) -> EmbeddingResult:
        """Async generate embeddings for texts."""
        pass
    
    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Generate embedding for a single query."""
        pass
    
    @abstractmethod
    async def aembed_query(self, text: str) -> List[float]:
        """Async generate embedding for a single query."""
        pass
    
    def _get_text_hash(self, text: str) -> str:
        """Generate hash for text."""
        return hashlib.sha256(text.encode()).hexdigest()[:16]
    
    def _batch_texts(self, texts: List[str], batch_size: int) -> List[List[str]]:
        """Split texts into batches."""
        return [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
    
    def _count_tokens(self, texts: List[str]) -> int:
        """Count total tokens (approximate)."""
        # Approximate: 1 token ≈ 4 chars for English
        return sum(len(t) // 4 for t in texts)


class EmbeddingCache:
    """Cache for embeddings with multiple backends."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_embedding_config()
        cache_config = self.config.get("cache", {})
        
        self.enabled = cache_config.get("enabled", True)
        self.backend = cache_config.get("backend", "redis")
        self.ttl = cache_config.get("ttl", 604800)
        self.max_entries = cache_config.get("max_entries", 1000000)
        self.key_prefix = cache_config.get("key_prefix", "emb:")
        self.compression = cache_config.get("compression", True)
        
        self._redis = None
        self._memory_cache: Dict[str, Any] = {}
    
    async def get(self, text_hash: str, model: str) -> Optional[List[float]]:
        """Get embedding from cache."""
        if not self.enabled:
            return None
        
        key = f"{self.key_prefix}{model}:{text_hash}"
        
        if self.backend == "redis":
            return await self._get_redis(key)
        elif self.backend == "memory":
            return self._get_memory(key)
        return None
    
    async def set(self, text_hash: str, model: str, embedding: List[float]) -> bool:
        """Store embedding in cache."""
        if not self.enabled:
            return False
        
        key = f"{self.key_prefix}{model}:{text_hash}"
        
        if self.backend == "redis":
            return await self._set_redis(key, embedding)
        elif self.backend == "memory":
            return self._set_memory(key, embedding)
        return False
    
    async def _get_redis(self, key: str) -> Optional[List[float]]:
        """Get from Redis."""
        if self._redis is None:
            import redis.asyncio as redis
            redis_config = self.config.get("redis", {})
            self._redis = redis.Redis(
                host=redis_config.get("host", "localhost"),
                port=redis_config.get("port", 6379),
                db=redis_config.get("db", 0),
                password=redis_config.get("password"),
                decode_responses=False,
            )
        
        try:
            data = await self._redis.get(key)
            if data:
                import orjson
                return orjson.loads(data)
        except Exception:
            pass
        return None
    
    async def _set_redis(self, key: str, embedding: List[float]) -> bool:
        """Set in Redis."""
        if self._redis is None:
            import redis.asyncio as redis
            redis_config = self.config.get("redis", {})
            self._redis = redis.Redis(
                host=redis_config.get("host", "localhost"),
                port=redis_config.get("port", 6379),
                db=redis_config.get("db", 0),
                password=redis_config.get("password"),
                decode_responses=False,
            )
        
        try:
            import orjson
            data = orjson.dumps(embedding)
            await self._redis.setex(key, self.ttl, data)
            return True
        except Exception:
            return False
    
    def _get_memory(self, key: str) -> Optional[List[float]]:
        """Get from memory cache."""
        entry = self._memory_cache.get(key)
        if entry:
            entry["access_count"] += 1
            entry["last_accessed"] = datetime.now()
            return entry["embedding"]
        return None
    
    def _set_memory(self, key: str, embedding: List[float]) -> bool:
        """Set in memory cache."""
        if len(self._memory_cache) >= self.max_entries:
            # Remove oldest entry
            oldest = min(self._memory_cache.items(), key=lambda x: x[1]["last_accessed"])
            del self._memory_cache[oldest[0]]
        
        self._memory_cache[key] = {
            "embedding": embedding,
            "created_at": datetime.now(),
            "access_count": 1,
            "last_accessed": datetime.now(),
        }
        return True
    
    async def close(self):
        """Close connections."""
        if self._redis:
            await self._redis.close()


class EmbeddingPipeline:
    """Orchestrates embedding generation with caching and batching."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_embedding_config()
        self.embedder: Optional[BaseEmbedder] = None
        self.cache = EmbeddingCache(self.config)
        self._setup_embedder()
    
    def _setup_embedder(self):
        """Initialize embedder based on config."""
        default_model = self.config.get("default_model", "bge-m3")
        model_config = self.config.get("models", {}).get(default_model, {})
        
        provider = model_config.get("provider", "sentence-transformers")
        
        if provider == "sentence-transformers":
            from llm_rag_platform.embedding.bge import BGEEmbedder
            self.embedder = BGEEmbedder(self.config, default_model)
        elif provider == "openai":
            from llm_rag_platform.embedding.openai import OpenAIEmbedder
            self.embedder = OpenAIEmbedder(self.config, default_model)
        elif provider == "cohere":
            from llm_rag_platform.embedding.cohere import CohereEmbedder
            self.embedder = CohereEmbedder(self.config, default_model)
        elif provider == "instructor":
            from llm_rag_platform.embedding.instructor import InstructorEmbedder
            self.embedder = InstructorEmbedder(self.config, default_model)
        else:
            from llm_rag_platform.embedding.bge import BGEEmbedder
            self.embedder = BGEEmbedder(self.config, default_model)
    
    def embed(
        self,
        texts: List[str],
        use_cache: bool = True,
        batch_size: Optional[int] = None,
    ) -> List[List[float]]:
        """Generate embeddings with caching."""
        if not texts:
            return []
        
        batch_size = batch_size or self.config.get("processing", {}).get("batch_size", 32)
        use_cache = use_cache and self.cache.enabled
        
        # Check cache
        embeddings = [None] * len(texts)
        uncached_indices = []
        uncached_texts = []
        
        if use_cache:
            for i, text in enumerate(texts):
                text_hash = self.embedder._get_text_hash(text)
                cached = self.cache._get_memory(f"emb:{self.embedder.model_name}:{text_hash}")
                if cached:
                    embeddings[i] = cached
                else:
                    uncached_indices.append(i)
                    uncached_texts.append(text)
        else:
            uncached_indices = list(range(len(texts)))
            uncached_texts = texts
        
        # Generate uncached embeddings
        if uncached_texts:
            result = self.embedder.embed(uncached_texts)
            new_embeddings = result.embeddings
            
            # Store in cache
            if use_cache:
                for i, (idx, text) in enumerate(zip(uncached_indices, uncached_texts)):
                    embeddings[idx] = new_embeddings[i]
                    text_hash = self.embedder._get_text_hash(text)
                    self.cache._set_memory(
                        f"emb:{self.embedder.model_name}:{text_hash}",
                        new_embeddings[i],
                    )
            else:
                for i, idx in enumerate(uncached_indices):
                    embeddings[idx] = new_embeddings[i]
        
        return embeddings
    
    async def aembed(
        self,
        texts: List[str],
        use_cache: bool = True,
        batch_size: Optional[int] = None,
    ) -> List[List[float]]:
        """Async generate embeddings with caching."""
        # Similar to sync but with async cache operations
        return self.embed(texts, use_cache, batch_size)
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        return self.embed([text])[0]
    
    async def aembed_query(self, text: str) -> List[float]:
        """Async embed a single query."""
        return self.embed_query(text)
    
    def close(self):
        """Close connections."""
        import asyncio
        asyncio.run(self.cache.close())