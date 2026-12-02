"""A small end-to-end RAG pipeline backed by SQLite.

The first supported workflow is intentionally local and explicit:
load files -> chunk -> embed -> persist -> retrieve -> generate.
"""
from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol

from llm_rag_platform.embedding.sentence_transformer import SentenceTransformerEmbedder
from llm_rag_platform.vector_store.sqlite import SQLiteVectorStore


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".html", ".htm", ".pdf"}


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        ...

    def embed_query(self, query: str) -> list[float]:
        ...


class Generator(Protocol):
    async def generate(self, question: str, documents: Sequence[dict[str, Any]]) -> str:
        ...


@dataclass
class RAGResponse:
    """Answer and source information returned by a RAG query."""

    answer: str
    question: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    retrieval_time: float = 0.0
    generation_time: float = 0.0
    total_time: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _TextExtractor(HTMLParser):
    """Extract visible text from local HTML without executing page content."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, _attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._ignored_depth += 1
        elif tag.lower() in {"p", "div", "br", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._ignored_depth:
            self._ignored_depth -= 1
        elif tag.lower() in {"p", "div", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth and data.strip():
            self.parts.append(data.strip())

    def get_text(self) -> str:
        return "\n".join(part for part in self.parts if part).strip()


class OpenAICompatibleGenerator:
    """Generate grounded answers through an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.model = model or os.getenv("RAG_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )).rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.timeout = timeout

    async def generate(self, question: str, documents: Sequence[dict[str, Any]]) -> str:
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Configure an API key or inject a custom generator."
            )

        import httpx

        context_parts = []
        for document in documents:
            payload = document.get("payload", {})
            metadata = payload.get("metadata", {})
            source = metadata.get("source", "unknown source")
            context_parts.append(
                f"[{document['id']}] Source: {source}\n{payload.get('content', '')[:4000]}"
            )
        context = "\n\n---\n\n".join(context_parts)

        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only the supplied context. "
                    "If the context does not contain the answer, say that you do not know. "
                    "Cite supporting chunks with their exact IDs in square brackets, "
                    "for example [chunk-id]. Do not invent citations."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ]
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.0,
                },
            )
            response.raise_for_status()
            body = response.json()

        try:
            answer = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("The LLM endpoint returned an unexpected response") from exc
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("The LLM endpoint returned an empty answer")
        return answer.strip()


class RAGPipeline:
    """Local RAG workflow with persistent vectors and pluggable model clients."""

    def __init__(
        self,
        embedding_model: str | None = None,
        database_path: str | Path = "data/vectors.sqlite3",
        chunk_size: int = 1200,
        chunk_overlap: int = 180,
        embedder: Embedder | None = None,
        store: SQLiteVectorStore | None = None,
        generator: Generator | None = None,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be between zero and chunk_size - 1")

        resolved_model = embedding_model or os.getenv(
            "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
        )
        self.embedder = embedder or SentenceTransformerEmbedder(resolved_model)
        self.store = store or SQLiteVectorStore(database_path)
        self.generator = generator
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def _read_file(path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as exc:
                raise RuntimeError(
                    "PDF ingestion requires pypdf. Install it with: pip install pypdf"
                ) from exc
            reader = PdfReader(str(path))
            return "\n\n".join(page.extract_text() or "" for page in reader.pages)

        raw_text = path.read_text(encoding="utf-8-sig", errors="replace")
        if suffix in {".html", ".htm"}:
            parser = _TextExtractor()
            parser.feed(raw_text)
            return parser.get_text()
        return raw_text

    def _chunk_text(self, text: str) -> list[tuple[str, int, int]]:
        """Split text by character count while preferring natural boundaries."""
        normalized = text.strip()
        if not normalized:
            return []

        chunks: list[tuple[str, int, int]] = []
        start = 0
        text_length = len(normalized)
        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            if end < text_length:
                minimum_boundary = start + max(1, self.chunk_size // 2)
                candidates = [
                    normalized.rfind(separator, minimum_boundary, end)
                    for separator in ("\n\n", "\n", ". ", " ")
                ]
                boundary = max(candidates)
                if boundary > start:
                    end = boundary + (2 if normalized[boundary:boundary + 2] == "\n\n" else 1)

            chunk = normalized[start:end].strip()
            if chunk:
                chunks.append((chunk, start, end))
            if end >= text_length:
                break
            start = max(start + 1, end - self.chunk_overlap)
        return chunks

    def _collect_files(self, source: str | Path) -> list[Path]:
        path = Path(source).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Source does not exist: {path}")
        if path.is_file():
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"Unsupported file extension: {path.suffix}")
            return [path]
        if not path.is_dir():
            raise ValueError(f"Source is not a regular file or directory: {path}")
        return sorted(
            item for item in path.rglob("*")
            if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    def ingest_path(self, source: str | Path, collection: str = "default") -> dict[str, Any]:
        """Read, chunk, embed, and persist supported local files."""
        files = self._collect_files(source)
        all_chunks: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        for path in files:
            try:
                text = self._read_file(path)
                for index, (chunk, start, end) in enumerate(self._chunk_text(text)):
                    digest = hashlib.sha256(
                        f"{path.resolve()}:{index}:{chunk}".encode("utf-8")
                    ).hexdigest()
                    all_chunks.append(
                        {
                            "id": digest,
                            "content": chunk,
                            "metadata": {
                                "source": str(path.resolve()),
                                "chunk_index": index,
                                "start_char": start,
                                "end_char": end,
                            },
                        }
                    )
            except Exception as exc:
                errors.append({"source": str(path), "error": str(exc)})

        if not all_chunks:
            return {
                "collection": collection,
                "files_found": len(files),
                "chunks_stored": 0,
                "errors": errors,
            }

        vectors = self.embedder.embed_documents(
            [chunk["content"] for chunk in all_chunks]
        )
        if len(vectors) != len(all_chunks):
            raise RuntimeError("Embedder returned a different number of vectors than inputs")

        records = []
        for chunk, vector in zip(all_chunks, vectors, strict=True):
            records.append(
                {
                    "id": chunk["id"],
                    "vector": vector,
                    "payload": {
                        "content": chunk["content"],
                        "metadata": chunk["metadata"],
                    },
                    "metadata": chunk["metadata"],
                }
            )

        stored = self.store.upsert(collection, records)
        return {
            "collection": collection,
            "files_found": len(files),
            "chunks_stored": stored,
            "errors": errors,
        }

    async def query(
        self,
        question: str,
        collection: str = "default",
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> RAGResponse:
        """Retrieve relevant chunks and generate an answer grounded in them."""
        if not question.strip():
            raise ValueError("question must not be empty")
        started = time.perf_counter()

        retrieval_started = time.perf_counter()
        query_vector = self.embedder.embed_query(question)
        documents = self.store.search(
            collection,
            query_vector,
            top_k=top_k,
            score_threshold=score_threshold,
        )
        retrieval_time = time.perf_counter() - retrieval_started

        if not documents:
            total_time = time.perf_counter() - started
            return RAGResponse(
                answer="I could not find relevant information in the selected collection.",
                question=question,
                retrieval_time=retrieval_time,
                total_time=total_time,
            )

        generator = self.generator or OpenAICompatibleGenerator()
        generation_started = time.perf_counter()
        answer = await generator.generate(question, documents)
        generation_time = time.perf_counter() - generation_started
        total_time = time.perf_counter() - started

        sources = [
            {
                "id": item["id"],
                "score": item["score"],
                "content": item["payload"].get("content", ""),
                "metadata": item["payload"].get("metadata", {}),
            }
            for item in documents
        ]
        return RAGResponse(
            answer=answer,
            question=question,
            sources=sources,
            retrieval_time=retrieval_time,
            generation_time=generation_time,
            total_time=total_time,
        )

    def close(self) -> None:
        """Close the underlying vector database."""
        self.store.close()
