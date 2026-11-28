"""
BGE (BAAI General Embedding) embedder implementation.
"""
from typing import List, Optional
import torch
import numpy as np

from llm_rag_platform.embedding.base import BaseEmbedder, EmbeddingResult
from llm_rag_platform.config import load_embedding_config


class BGEEmbedder(BaseEmbedder):
    """BGE embedder using sentence-transformers."""
    
    def __init__(self, config=None, model_name: str = "bge-m3"):
        super().__init__(config)
        self.model_name = model_name
        
        # Load model config
        model_config = self.config.get("models", {}).get(model_name, {})
        self.dimensions = model_config.get("dimensions", 1024)
        self.max_seq_length = model_config.get("max_seq_length", 8192)
        self.pooling = model_config.get("pooling", "cls")
        self.normalize = model_config.get("normalize", True)
        self.batch_size = model_config.get("batch_size", 32)
        self.device = model_config.get("device", "auto")
        
        # Model specific
        hf_model_name = model_config.get("model_name", "BAAI/bge-m3")
        self.trust_remote_code = model_config.get("trust_remote_code", False)
        
        # BGE-M3 specific
        self.return_dense = model_config.get("return_dense", True)
        self.return_sparse = model_config.get("return_sparse", False)
        self.return_colbert = model_config.get("return_colbert", False)
        
        self._model = None
        self._tokenizer = None
    
    def _get_model(self):
        """Lazy load model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            
            # Determine device
            if self.device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = self.device
            
            self._model = SentenceTransformer(
                self.hf_model_name,
                device=device,
                trust_remote_code=self.trust_remote_code,
            )
            
            # Set max sequence length
            self._model.max_seq_length = self.max_seq_length
            
            # Enable flash attention if available
            try:
                self._model._first_module().auto_model.config._attn_implementation = "flash_attention_2"
            except Exception:
                pass
        
        return self._model
    
    def embed(self, texts: List[str]) -> EmbeddingResult:
        """Generate embeddings for texts."""
        import time
        start_time = time.time()
        
        model = self._get_model()
        
        # Prepare texts with prefixes if needed
        processed_texts = texts
        
        # Generate embeddings
        embeddings = model.encode(
            processed_texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        
        # Handle different return types for BGE-M3
        if hasattr(embeddings, 'dense'):
            # BGE-M3 returns object with dense, sparse, colbert
            dense_embeddings = embeddings.dense
            if self.return_sparse and hasattr(embeddings, 'sparse'):
                # Handle sparse embeddings
                pass
            if self.return_colbert and hasattr(embeddings, 'colbert'):
                # Handle ColBERT embeddings
                pass
            embeddings = dense_embeddings
        
        # Convert to list
        embedding_list = embeddings.tolist()
        
        processing_time = time.time() - start_time
        token_count = sum(len(t) // 4 for t in texts)
        
        return EmbeddingResult(
            texts=texts,
            embeddings=embedding_list,
            model=self.model_name,
            dimensions=self.dimensions,
            processing_time=processing_time,
            token_count=token_count,
            metadata={
                "device": str(self._get_model().device),
                "pooling": self.pooling,
                "normalize": self.normalize,
            },
        )
    
    async def aembed(self, texts: List[str]) -> EmbeddingResult:
        """Async embed - runs sync version in thread pool."""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed, texts)
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        result = self.embed([text])
        return result.embeddings[0]
    
    async def aembed_query(self, text: str) -> List[float]:
        """Async embed query."""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed_query, text)


class E5Embedder(BaseEmbedder):
    """E5 embedder (multilingual)."""
    
    def __init__(self, config=None, model_name: str = "e5-mistral"):
        super().__init__(config)
        self.model_name = model_name
        
        model_config = self.config.get("models", {}).get(model_name, {})
        self.dimensions = model_config.get("dimensions", 4096)
        self.max_seq_length = model_config.get("max_seq_length", 4096)
        self.pooling = model_config.get("pooling", "last_token")
        self.normalize = model_config.get("normalize", True)
        self.batch_size = model_config.get("batch_size", 8)
        self.device = model_config.get("device", "auto")
        
        hf_model_name = model_config.get("model_name", "intfloat/e5-mistral-7b-instruct")
        self.trust_remote_code = model_config.get("trust_remote_code", True)
        
        # E5 specific prefixes
        self.query_prefix = model_config.get("query_prefix", "query: ")
        self.passage_prefix = model_config.get("passage_prefix", "passage: ")
        
        self._model = None
    
    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            
            if self.device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = self.device
            
            self._model = SentenceTransformer(
                self.hf_model_name,
                device=device,
                trust_remote_code=self.trust_remote_code,
            )
            self._model.max_seq_length = self.max_seq_length
        
        return self._model
    
    def _add_prefixes(self, texts: List[str], is_query: bool = False) -> List[str]:
        """Add E5 prefixes."""
        prefix = self.query_prefix if is_query else self.passage_prefix
        return [prefix + text for text in texts]
    
    def embed(self, texts: List[str]) -> EmbeddingResult:
        import time
        start_time = time.time()
        
        model = self._get_model()
        
        # Add passage prefix for documents
        processed_texts = self._add_prefixes(texts, is_query=False)
        
        embeddings = model.encode(
            processed_texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        
        embedding_list = embeddings.tolist()
        processing_time = time.time() - start_time
        token_count = sum(len(t) // 4 for t in texts)
        
        return EmbeddingResult(
            texts=texts,
            embeddings=embedding_list,
            model=self.model_name,
            dimensions=self.dimensions,
            processing_time=processing_time,
            token_count=token_count,
        )
    
    async def aembed(self, texts: List[str]) -> EmbeddingResult:
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed, texts)
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query with query prefix."""
        model = self._get_model()
        processed = self.query_prefix + text
        embedding = model.encode(
            [processed],
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        return embedding[0].tolist()
    
    async def aembed_query(self, text: str) -> List[float]:
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed_query, text)


class BGELargeEmbedder(BGEEmbedder):
    """BGE Large English embedder."""
    
    def __init__(self, config=None):
        super().__init__(config, "bge-large")


class E5LargeEmbedder(E5Embedder):
    """E5 Large multilingual embedder."""
    
    def __init__(self, config=None):
        super().__init__(config, "e5-large")
    
    def _add_prefixes(self, texts: List[str], is_query: bool = False) -> List[str]:
        # E5-large uses different prefixes
        prefix = "query: " if is_query else "passage: "
        return [prefix + text for text in texts]