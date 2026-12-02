# LLM/RAG Platform

A Python project for building a local retrieval-augmented generation (RAG) workflow. The repository is being developed incrementally; the currently supported workflow is intentionally smaller than the long-term roadmap.

## Current capabilities

- Ingest local TXT, Markdown, HTML, and PDF files.
- Split source text into overlapping chunks.
- Generate multilingual dense embeddings with Sentence Transformers.
- Persist vectors and source metadata in SQLite.
- Retrieve the most similar chunks with exact cosine similarity.
- Generate context-grounded answers through an OpenAI-compatible Chat Completions API.
- Return retrieved source IDs, paths, and similarity scores with each answer.

SQLite performs an exact scan. It is suitable for local development and small collections, not a distributed or high-scale vector database.

## Requirements

- Python 3.11 or newer.
- An internet connection for the first download of the embedding model, unless the model is already cached locally.
- An OpenAI-compatible LLM endpoint and API key for answer generation. Ingestion and retrieval do not require an LLM API key.

## Installation

From the repository root:

~~~bash
python -m pip install --upgrade pip
python -m pip install -e ".[rag]"
~~~

The rag extra installs Sentence Transformers and PDF support. The embedding model defaults to intfloat/multilingual-e5-small and is downloaded lazily on first use.

## Configuration

Set the API key used for answer generation:

**PowerShell**

~~~powershell
$env:OPENAI_API_KEY = "your-api-key"
~~~

**Linux / macOS**

~~~bash
export OPENAI_API_KEY="your-api-key"
~~~

Optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| OPENAI_BASE_URL | https://api.openai.com/v1 | OpenAI-compatible API base URL |
| RAG_MODEL | gpt-4o-mini | Chat completion model |
| EMBEDDING_MODEL | intfloat/multilingual-e5-small | Document/query embedding model |

For a compatible local endpoint, set OPENAI_BASE_URL to that server's /v1 URL and provide the API key expected by that server.

## Quick start

### 1. Ingest documents

~~~bash
python -m llm_rag_platform.cli.main ingest --source ./knowledge --collection default
~~~

The command creates data/vectors.sqlite3 by default. You can choose a different database path:

~~~bash
python -m llm_rag_platform.cli.main ingest --source ./knowledge --collection default --database ./data/my-index.sqlite3
~~~

### 2. Ask a question

~~~bash
python -m llm_rag_platform.cli.main query --question "What does the knowledge base say about X?" --collection default
~~~

Use the same database path and embedding model for ingestion and querying. The CLI exposes --database and --embedding-model on both commands.

### 3. Python API

~~~python
import asyncio

from llm_rag_platform.rag import RAGPipeline

pipeline = RAGPipeline(database_path="data/vectors.sqlite3")
try:
    indexed = pipeline.ingest_path("./knowledge", collection="default")
    print(indexed)

    response = asyncio.run(
        pipeline.query("What does the documentation say about X?", top_k=5)
    )
    print(response.answer)
    print(response.sources)
finally:
    pipeline.close()
~~~

## Tests

Install the lightweight test dependencies and run the unit suite:

~~~bash
python -m pip install --no-deps -e .
python -m pip install -r requirements-ci.txt
python -m pytest tests/unit -q
~~~

The RAG unit tests use deterministic fake embedding and generation clients; they do not download models or call external APIs.

## Current limitations

The current MVP does not yet implement or claim support for:

- Milvus, Qdrant, Pinecone, distributed vector search, or hybrid BM25 search.
- Cross-encoder reranking, query rewriting, multi-hop retrieval, or graph RAG.
- Streaming generation, a FastAPI serving gateway, or authentication/rate limiting.
- Fine-tuning, evaluation frameworks, guardrail pipelines, or production observability.
- Remote web crawling, Notion/Confluence ingestion, or database connectors.
- Docker-based deployment.

These capabilities remain future work and will be added only with working implementations and tests. The legacy modules and configuration files are retained during the staged refactor, but they should not be interpreted as evidence that those integrations are operational.

## Roadmap

1. Stabilize the local RAG workflow and its automated tests.
2. Add a real API layer and robust document lifecycle operations.
3. Add optional production vector-store adapters.
4. Add evaluation, guardrails, and operational monitoring.
5. Revisit Docker and deployment only after the application interfaces are stable.

## License

MIT. See LICENSE.
