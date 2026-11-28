"""
Base classes for RAG pipeline.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, AsyncIterator
from datetime import datetime
from enum import Enum

from llm_rag_platform.config import load_rag_config


class RAGMode(str, Enum):
    """RAG pipeline modes."""
    NAIVE = "naive"
    HYBRID = "hybrid"
    MULTI_HOP = "multi_hop"
    GRAPH = "graph"
    RECURSIVE = "recursive"
    ADAPTIVE = "adaptive"


@dataclass
class RetrievalResult:
    """Result of retrieval step."""
    documents: List[Dict[str, Any]]
    query: str
    rewritten_queries: List[str] = field(default_factory=list)
    retrieval_time: float = 0.0
    total_candidates: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGResult:
    """Complete RAG pipeline result."""
    answer: str
    query: str
    rewritten_query: str = ""
    retrieved_documents: List[Dict[str, Any]] = field(default_factory=list)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    generation_time: float = 0.0
    retrieval_time: float = 0.0
    total_time: float = 0.0
    tokens_used: Dict[str, int] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    mode: str = ""
    confidence: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "query": self.query,
            "rewritten_query": self.rewritten_query,
            "retrieved_documents": self.retrieved_documents,
            "citations": self.citations,
            "generation_time": self.generation_time,
            "retrieval_time": self.retrieval_time,
            "total_time": self.total_time,
            "tokens_used": self.tokens_used,
            "metadata": self.metadata,
            "mode": self.mode,
            "confidence": self.confidence,
        }


@dataclass
class RetrievalConfig:
    """Configuration for retrieval step."""
    top_k: int = 20
    score_threshold: float = 0.5
    enable_hybrid: bool = True
    enable_rerank: bool = True
    rerank_top_k: int = 10
    enable_mmr: bool = True
    mmr_lambda: float = 0.5
    metadata_filter: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationConfig:
    """Configuration for generation step."""
    model: str = "gpt-4o-mini"
    temperature: float = 0.1
    max_tokens: int = 2048
    top_p: float = 0.95
    system_prompt: str = ""
    response_format: str = "text"  # text, json, json_schema
    stream: bool = True


class BaseRetriever(ABC):
    """Abstract base class for retrievers."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_rag_config()
        self.retrieval_config = RetrievalConfig(**self.config.get("retrieval", {}))
    
    @abstractmethod
    async def retrieve(self, query: str, config: Optional[RetrievalConfig] = None) -> RetrievalResult:
        """Retrieve relevant documents."""
        pass
    
    @abstractmethod
    async def retrieve_batch(self, queries: List[str], config: Optional[RetrievalConfig] = None) -> List[RetrievalResult]:
        """Batch retrieval."""
        pass


class BaseReranker(ABC):
    """Abstract base class for rerankers."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_rag_config()
        self.rerank_config = self.config.get("reranking", {})
    
    @abstractmethod
    async def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """Rerank documents."""
        pass


class BaseGenerator(ABC):
    """Abstract base class for generators."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_rag_config()
        self.generation_config = GenerationConfig(**self.config.get("generation", {}))
    
    @abstractmethod
    async def generate(
        self,
        query: str,
        context: List[Dict[str, Any]],
        config: Optional[GenerationConfig] = None,
    ) -> str:
        """Generate answer from context."""
        pass
    
    @abstractmethod
    async def generate_stream(
        self,
        query: str,
        context: List[Dict[str, Any]],
        config: Optional[GenerationConfig] = None,
    ) -> AsyncIterator[str]:
        """Stream generation."""
        pass


class BaseQueryRewriter(ABC):
    """Abstract base class for query rewriters."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_rag_config()
        self.rewrite_config = self.config.get("query_processing", {})
    
    @abstractmethod
    async def rewrite(self, query: str) -> List[str]:
        """Rewrite query into multiple queries."""
        pass


class RAGPipeline:
    """Main RAG pipeline orchestrating retrieval, reranking, and generation."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_rag_config()
        self.mode = RAGMode(self.config.get("mode", "hybrid"))
        
        # Initialize components
        self.retriever: Optional[BaseRetriever] = None
        self.reranker: Optional[BaseReranker] = None
        self.generator: Optional[BaseGenerator] = None
        self.query_rewriter: Optional[BaseQueryRewriter] = None
        
        self._setup_components()
    
    def _setup_components(self):
        """Initialize pipeline components."""
        from llm_rag_platform.rag.retriever import HybridRetriever
        from llm_rag_platform.rag.reranker import CrossEncoderReranker
        from llm_rag_platform.rag.generator import OpenAIGenerator
        from llm_rag_platform.rag.query_rewriter import LLMQueryRewriter
        
        self.retriever = HybridRetriever(self.config)
        self.reranker = CrossEncoderReranker(self.config)
        self.generator = OpenAIGenerator(self.config)
        self.query_rewriter = LLMQueryRewriter(self.config)
    
    async def query(
        self,
        question: str,
        retrieval_config: Optional[RetrievalConfig] = None,
        generation_config: Optional[GenerationConfig] = None,
    ) -> RAGResult:
        """Execute full RAG pipeline."""
        import time
        start_time = time.time()
        
        # Query rewriting
        rewritten_query = question
        if self.config.get("query_processing", {}).get("rewriting", {}).get("enabled", True):
            rewritten_queries = await self.query_rewriter.rewrite(question)
            rewritten_query = " ".join(rewritten_queries) if rewritten_queries else question
        
        # Retrieval
        retrieval_start = time.time()
        retrieval_result = await self.retriever.retrieve(rewritten_query, retrieval_config)
        retrieval_time = time.time() - retrieval_start
        
        documents = retrieval_result.documents
        
        # Reranking
        if self.config.get("retrieval", {}).get("enable_rerank", True):
            documents = await self.reranker.rerank(
                rewritten_query,
                documents,
                self.config.get("retrieval", {}).get("rerank_top_k", 10),
            )
        
        # MMR Diversification
        if self.config.get("retrieval", {}).get("enable_mmr", True):
            documents = self._apply_mmr(documents, rewritten_query)
        
        # Generation
        generation_start = time.time()
        answer = await self.generator.generate(rewritten_query, documents, generation_config)
        generation_time = time.time() - generation_start
        
        # Extract citations
        citations = self._extract_citations(answer, documents)
        
        total_time = time.time() - start_time
        
        return RAGResult(
            answer=answer,
            query=question,
            rewritten_query=rewritten_query,
            retrieved_documents=documents,
            citations=citations,
            generation_time=generation_time,
            retrieval_time=retrieval_time,
            total_time=total_time,
            mode=self.mode.value,
            metadata={
                "num_documents_retrieved": len(retrieval_result.documents),
                "num_documents_used": len(documents),
            },
        )
    
    async def query_stream(
        self,
        question: str,
        retrieval_config: Optional[RetrievalConfig] = None,
        generation_config: Optional[GenerationConfig] = None,
    ) -> AsyncIterator[str]:
        """Stream RAG pipeline response."""
        # Retrieval (same as query)
        retrieval_config = retrieval_config or RetrievalConfig()
        retrieval_result = await self.retriever.retrieve(question, retrieval_config)
        
        documents = retrieval_result.documents
        if self.config.get("retrieval", {}).get("enable_rerank", True):
            documents = await self.reranker.rerank(
                question, documents, retrieval_config.rerank_top_k
            )
        
        # Stream generation
        async for chunk in self.generator.generate_stream(question, documents, generation_config):
            yield chunk
    
    def _apply_mmr(self, documents: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
        """Apply Maximum Marginal Relevance for diversification."""
        if len(documents) <= 1:
            return documents
        
        # Simple MMR implementation
        lambda_param = self.config.get("retrieval", {}).get("mmr_lambda", 0.5)
        
        selected = [documents[0]]
        remaining = documents[1:]
        
        while remaining and len(selected) < self.config.get("retrieval", {}).get("top_k", 10):
            best_score = -1
            best_doc = None
            
            for doc in remaining:
                relevance = doc.get("score", 0)
                # Calculate diversity (simplified)
                diversity = 1.0 - max(
                    self._similarity(doc["content"], sel["content"])
                    for sel in selected
                )
                mmr_score = lambda_param * relevance + (1 - lambda_param) * diversity
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_doc = doc
            
            if best_doc:
                selected.append(best_doc)
                remaining.remove(best_doc)
        
        return selected
    
    def _similarity(self, text1: str, text2: str) -> float:
        """Simple text similarity (Jaccard)."""
        set1 = set(text1.lower().split())
        set2 = set(text2.lower().split())
        if not set1 or not set2:
            return 0.0
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0.0
    
    def _extract_citations(self, answer: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract citations from answer."""
        import re
        
        citations = []
        # Find citation patterns like [doc_1], [1], etc.
        citation_pattern = r'\[(doc_\d+|\d+)\]'
        matches = re.findall(citation_pattern, answer)
        
        for match in matches:
            try:
                if match.startswith("doc_"):
                    idx = int(match[4:]) - 1
                else:
                    idx = int(match) - 1
                
                if 0 <= idx < len(documents):
                    doc = documents[idx]
                    citations.append({
                        "citation_id": match,
                        "document_id": doc.get("id", ""),
                        "content": doc.get("content", "")[:200],
                        "metadata": doc.get("metadata", {}),
                    })
            except (ValueError, IndexError):
                continue
        
        return citations