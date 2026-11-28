"""
Unit tests for ingestion module.
"""
import pytest
from pathlib import Path
from unittest.mock import Mock, AsyncMock, patch

from llm_rag_platform.ingestion.base import (
    Document,
    IngestionResult,
    IngestionPipeline,
)
from llm_rag_platform.ingestion.chunker import RecursiveChunker
from llm_rag_platform.ingestion.metadata import EntityEnricher


class TestDocument:
    """Tests for Document dataclass."""

    def test_document_creation(self):
        """Test document creation with auto-generated ID."""
        doc = Document(
            content="Test content",
            metadata={"source": "test"},
        )
        assert doc.content == "Test content"
        assert doc.metadata["source"] == "test"
        assert doc.id is not None
        assert len(doc.id) > 0

    def test_document_with_custom_id(self):
        """Test document with custom ID."""
        doc = Document(
            id="custom_id",
            content="Test content",
            metadata={},
        )
        assert doc.id == "custom_id"

    def test_document_to_dict(self):
        """Test document serialization."""
        doc = Document(
            id="test_id",
            content="Test content",
            metadata={"key": "value"},
        )
        doc_dict = doc.to_dict()
        assert doc_dict["id"] == "test_id"
        assert doc_dict["content"] == "Test content"
        assert doc_dict["metadata"]["key"] == "value"

    def test_document_from_dict(self):
        """Test document deserialization."""
        data = {
            "id": "test_id",
            "content": "Test content",
            "metadata": {"key": "value"},
            "embedding": [0.1, 0.2, 0.3],
        }
        doc = Document.from_dict(data)
        assert doc.id == "test_id"
        assert doc.content == "Test content"
        assert doc.metadata["key"] == "value"
        assert doc.embedding == [0.1, 0.2, 0.3]


class TestIngestionResult:
    """Tests for IngestionResult dataclass."""

    def test_result_creation(self):
        """Test result creation."""
        result = IngestionResult(
            documents=[],
            source_path="/test/path",
            source_type="pdf",
        )
        assert result.source_path == "/test/path"
        assert result.source_type == "pdf"
        assert result.documents == []

    def test_result_to_dict(self):
        """Test result serialization."""
        result = IngestionResult(
            documents=[],
            source_path="/test/path",
            source_type="pdf",
            stats={"loaded": 1, "chunked": 5},
            errors=["error1"],
        )
        result_dict = result.to_dict()
        assert result_dict["source_path"] == "/test/path"
        assert result_dict["stats"]["loaded"] == 1
        assert result_dict["errors"] == ["error1"]


class TestRecursiveChunker:
    """Tests for RecursiveChunker."""

    @pytest.fixture
    def chunker(self):
        """Create chunker instance."""
        config = {
            "chunking": {
                "recursive": {
                    "chunk_size": 10,
                    "chunk_overlap": 2,
                    "separators": ["\n\n", "\n", ". ", " ", ""],
                },
            },
        }
        return RecursiveChunker(config)

    def test_chunk_short_text(self, chunker):
        """Test chunking short text (no chunking needed)."""
        doc = Document(
            id="test",
            content="Short text.",
            metadata={},
        )
        chunks = chunker.chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].content == "Short text."

    def test_chunk_long_text(self, chunker):
        """Test chunking long text."""
        long_text = " ".join(["This is a sentence."] * 20)  # ~400 chars
        doc = Document(
            id="test",
            content=long_text,
            metadata={},
        )
        chunks = chunker.chunk(doc)
        assert len(chunks) > 1
        # Check overlap
        for i in range(len(chunks) - 1):
            # Last 20 chars of chunk i should match start of chunk i+1
            pass  # Overlap verification would need more detailed check

    def test_chunk_with_separators(self, chunker):
        """Test chunking respects separators."""
        text = "Paragraph 1.\n\nParagraph 2.\n\nParagraph 3."
        doc = Document(id="test", content=text, metadata={})
        chunks = chunker.chunk(doc)
        # Should split on \n\n
        assert len(chunks) >= 2


class TestEntityEnricher:
    """Tests for EntityEnricher."""

    @pytest.fixture
    def enricher(self):
        """Create enricher instance."""
        config = {
            "metadata": {
                "extract_entities": True,
                "entity_types": ["PERSON", "EMAIL", "PHONE"],
                "languages": ["en"],
            },
        }
        return EntityEnricher(config)

    @pytest.mark.asyncio
    async def test_enrich_with_email(self, enricher):
        """Test entity extraction with email."""
        doc = Document(
            id="test",
            content="Contact John Doe at john@example.com for more info.",
            metadata={},
        )
        enriched = await enricher.enrich(doc)
        assert "entities" in enriched.metadata
        entities = enriched.metadata["entities"]
        email_entities = [e for e in entities if e["label"] == "EMAIL"]
        assert len(email_entities) > 0
        assert email_entities[0]["text"] == "john@example.com"

    @pytest.mark.asyncio
    async def test_enrich_with_phone(self, enricher):
        """Test entity extraction with phone number."""
        doc = Document(
            id="test",
            content="Call us at 09123456789 for support.",
            metadata={},
        )
        enriched = await enricher.enrich(doc)
        entities = enriched.metadata.get("entities", [])
        phone_entities = [e for e in entities if e["label"] == "PHONE"]
        assert len(phone_entities) > 0

    def test_can_enrich(self, enricher):
        """Test can_enrich logic."""
        short_doc = Document(id="test", content="Hi", metadata={})
        long_doc = Document(id="test", content="This is a longer document with substantially more content to analyze.", metadata={})
        assert not enricher.can_enrich(short_doc)
        assert enricher.can_enrich(long_doc)


class TestIngestionPipeline:
    """Tests for IngestionPipeline."""

    @pytest.fixture
    def pipeline(self):
        """Create pipeline instance."""
        config = {
            "sources": {
                "local": {
                    "extensions": [".txt", ".md"],
                },
            },
            "chunking": {
                "strategy": "recursive",
                "recursive": {
                    "chunk_size": 10,
                    "chunk_overlap": 2,
                },
            },
            "metadata": {
                "extract_entities": False,
                "extract_keywords": False,
            },
            "post_processing": {
                "filter_min_length": 10,
                "filter_max_length": 10000,
            },
        }
        return IngestionPipeline(config)

    @pytest.mark.asyncio
    async def test_process_text_file(self, pipeline, tmp_path):
        """Test processing a text file."""
        # Create test file
        test_file = tmp_path / "test.txt"
        test_file.write_text("This is a test document. It has multiple sentences. Each sentence is processed.")

        result = await pipeline.process_file(str(test_file))

        assert result.source_path == str(test_file)
        assert result.source_type == "markdown"
        assert len(result.documents) > 0
        assert len(result.errors) == 0

    @pytest.mark.asyncio
    async def test_process_nonexistent_file(self, pipeline):
        """Test processing nonexistent file."""
        result = await pipeline.process_file("/nonexistent/path.txt")
        assert len(result.documents) == 0
        assert len(result.errors) > 0

    @pytest.mark.asyncio
    async def test_process_directory(self, pipeline, tmp_path):
        """Test processing a directory."""
        # Create test files
        (tmp_path / "doc1.txt").write_text("Document 1 content.")
        (tmp_path / "doc2.md").write_text("# Document 2\n\nContent here.")
        (tmp_path / "ignore.pdf").write_text("PDF content")  # Should be ignored

        results = await pipeline.process_directory(str(tmp_path))

        assert len(results) == 2  # Only .txt and .md files
        total_docs = sum(len(r.documents) for r in results)
        assert total_docs > 0


# Fixtures
@pytest.fixture
def tmp_path(tmpdir):
    """Convert tmpdir to Path."""
    return Path(tmpdir)