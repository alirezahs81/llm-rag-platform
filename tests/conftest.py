"""
Pytest configuration and fixtures for LLM/RAG Platform tests.
"""
import pytest
import asyncio
from typing import AsyncGenerator, Generator
from unittest.mock import Mock, AsyncMock
from datetime import datetime
from pathlib import Path
import tempfile
import os

# Set test environment
os.environ["ENVIRONMENT"] = "test"
os.environ["LOG_LEVEL"] = "DEBUG"
os.environ["OPENAI_API_KEY"] = "test-key"
os.environ["ANTHROPIC_API_KEY"] = "test-key"


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def sample_documents() -> list:
    """Sample documents for testing."""
    return [
        {
            "id": "doc_1",
            "content": "The quick brown fox jumps over the lazy dog.",
            "metadata": {"source": "test", "page": 1},
        },
        {
            "id": "doc_2",
            "content": "Machine learning is a subset of artificial intelligence.",
            "metadata": {"source": "test", "page": 2},
        },
        {
            "id": "doc_3",
            "content": "Python is a popular programming language for data science.",
            "metadata": {"source": "test", "page": 3},
        },
    ]


@pytest.fixture
def mock_embedding_model():
    """Mock embedding model for testing."""
    model = Mock()
    model.encode = Mock(return_value=[[0.1] * 1024, [0.2] * 1024, [0.3] * 1024])
    model.max_seq_length = 8192
    return model


@pytest.fixture
def mock_vector_store():
    """Mock vector store for testing."""
    store = AsyncMock()
    store.upsert = AsyncMock(return_value=True)
    store.search = AsyncMock(return_value=[
        {"id": "doc_1", "score": 0.9, "payload": {"content": "test content"}},
        {"id": "doc_2", "score": 0.8, "payload": {"content": "another content"}},
    ])
    store.get = AsyncMock(return_value=[
        {"id": "doc_1", "vector": [0.1] * 1024, "payload": {"content": "test content"}},
    ])
    store.delete = AsyncMock(return_value=True)
    return store


@pytest.fixture
def mock_llm_client():
    """Mock LLM client for testing."""
    client = AsyncMock()
    client.chat.completions.create = AsyncMock(return_value=Mock(
        choices=[Mock(message=Mock(content="Test response"))],
        usage=Mock(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    ))
    return client


@pytest.fixture
def test_config() -> dict:
    """Test configuration."""
    return {
        "ingestion": {
            "chunking": {
                "strategy": "recursive",
                "recursive": {
                    "chunk_size": 100,
                    "chunk_overlap": 20,
                },
            },
        },
        "embedding": {
            "default_model": "test-model",
            "models": {
                "test-model": {
                    "provider": "sentence-transformers",
                    "model_name": "test-model",
                    "dimensions": 128,
                    "batch_size": 2,
                },
            },
            "cache": {
                "enabled": False,
            },
        },
        "vector_store": {
            "default_provider": "memory",
        },
        "rag": {
            "mode": "hybrid",
            "retrieval": {
                "top_k": 5,
                "enable_rerank": False,
            },
            "generation": {
                "model": "test-model",
                "temperature": 0.0,
            },
        },
    }


@pytest.fixture
def mock_guardrail_pipeline():
    """Mock guardrail pipeline for testing."""
    pipeline = Mock()
    pipeline.check_input = Mock(return_value=[])
    pipeline.check_output = Mock(return_value=[])
    pipeline.apply_modifications = Mock(side_effect=lambda x, y: x)
    return pipeline


# Async fixtures
@pytest.fixture
async def async_temp_dir() -> AsyncGenerator[Path, None]:
    """Async temporary directory."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


# Markers
def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line("markers", "unit: Unit tests")
    config.addinivalue_line("markers", "integration: Integration tests")
    config.addinivalue_line("markers", "e2e: End-to-end tests")
    config.addinivalue_line("markers", "slow: Slow tests")
    config.addinivalue_line("markers", "gpu: Tests requiring GPU")
    config.addinivalue_line("markers", "network: Tests requiring network access")


# Custom assertions
def pytest_assertrepr_compare(op, left, right):
    """Custom assertion representations."""
    if isinstance(left, dict) and isinstance(right, dict) and op == "==":
        return [
            "Dict comparison failed:",
            f"  Left:  {left}",
            f"  Right: {right}",
            f"  Diff:  {set(left.items()) ^ set(right.items())}",
        ]