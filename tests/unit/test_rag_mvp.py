"""Unit tests for the first local RAG workflow."""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from llm_rag_platform.rag.pipeline import RAGPipeline
from llm_rag_platform.vector_store.sqlite import SQLiteVectorStore


class FakeEmbedder:
    """Small deterministic embedder for tests; no model download is needed."""

    @staticmethod
    def _vector(text: str) -> list[float]:
        normalized = text.lower()
        return [
            float("python" in normalized),
            float("finance" in normalized),
            float("machine learning" in normalized),
            1.0,
        ]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vector(query)


class FakeGenerator:
    async def generate(self, question: str, documents: Sequence[dict[str, Any]]) -> str:
        assert question
        assert documents
        return f"Grounded answer based on {len(documents)} source(s)."


def test_sqlite_vector_store_persists_and_searches(tmp_path: Path) -> None:
    database = tmp_path / "vectors.sqlite3"
    store = SQLiteVectorStore(database)
    written = store.upsert(
        "docs",
        [
            {
                "id": "python-doc",
                "vector": [1.0, 0.0, 0.0],
                "payload": {"content": "Python is a language."},
                "metadata": {"source": "python.txt"},
            },
            {
                "id": "finance-doc",
                "vector": [0.0, 1.0, 0.0],
                "payload": {"content": "Finance information."},
                "metadata": {"source": "finance.txt"},
            },
        ],
    )
    assert written == 2
    store.close()

    reopened = SQLiteVectorStore(database)
    results = reopened.search("docs", [0.9, 0.1, 0.0], top_k=1)
    assert len(results) == 1
    assert results[0]["id"] == "python-doc"
    assert results[0]["payload"]["content"] == "Python is a language."
    assert reopened.count("docs") == 2
    reopened.close()


def test_sqlite_vector_store_rejects_dimension_mismatch(tmp_path: Path) -> None:
    store = SQLiteVectorStore(tmp_path / "vectors.sqlite3")
    store.upsert(
        "docs",
        [{"id": "one", "vector": [1.0, 0.0], "payload": {}, "metadata": {}}],
    )
    with pytest.raises(ValueError, match="expects 2 dimensions"):
        store.upsert(
            "docs",
            [{"id": "two", "vector": [1.0, 0.0, 0.0], "payload": {}, "metadata": {}}],
        )
    store.close()


def test_chunker_creates_overlapping_chunks(tmp_path: Path) -> None:
    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        store=SQLiteVectorStore(tmp_path / "vectors.sqlite3"),
        generator=FakeGenerator(),
        chunk_size=80,
        chunk_overlap=15,
    )
    chunks = pipeline._chunk_text("Python is useful for data processing. " * 12)
    assert len(chunks) > 1
    assert all(content for content, _, _ in chunks)
    assert chunks[0][1] == 0
    pipeline.close()


def test_end_to_end_local_ingestion_and_query(tmp_path: Path) -> None:
    source = tmp_path / "knowledge"
    source.mkdir()
    (source / "python.txt").write_text(
        "Python is a programming language used for automation and machine learning. "
        "It has a large ecosystem for data processing.",
        encoding="utf-8",
    )
    (source / "finance.txt").write_text(
        "Finance teams analyze budgets, cash flow, and investment risk.",
        encoding="utf-8",
    )

    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        store=SQLiteVectorStore(tmp_path / "vectors.sqlite3"),
        generator=FakeGenerator(),
        chunk_size=500,
        chunk_overlap=40,
    )
    ingestion = pipeline.ingest_path(source, collection="test")
    assert ingestion["files_found"] == 2
    assert ingestion["chunks_stored"] == 2
    assert ingestion["errors"] == []

    response = asyncio.run(
        pipeline.query("What is Python used for?", collection="test", top_k=1)
    )
    assert response.answer.startswith("Grounded answer")
    assert len(response.sources) == 1
    assert response.sources[0]["metadata"]["source"].endswith("python.txt")
    pipeline.close()


def test_query_returns_clear_message_for_empty_collection(tmp_path: Path) -> None:
    pipeline = RAGPipeline(
        embedder=FakeEmbedder(),
        store=SQLiteVectorStore(tmp_path / "vectors.sqlite3"),
        generator=FakeGenerator(),
    )
    response = asyncio.run(pipeline.query("What is Python?", collection="empty"))
    assert "could not find relevant information" in response.answer.lower()
    assert response.sources == []
    pipeline.close()


def test_yaml_config_loaders_resolve_project_config_directory() -> None:
    from llm_rag_platform.config import load_ingestion_config, load_rag_config

    ingestion_config = load_ingestion_config()
    rag_config = load_rag_config()

    assert "chunking" in ingestion_config
    assert "sources" in ingestion_config
    assert "retrieval" in rag_config
    assert "generation" in rag_config
