# 🤖 LLM/RAG Production Platform

[![CI](https://github.com/alirezahs81/llm-rag-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/alirezahs81/llm-rag-platform/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue?logo=docker&logoColor=white)](https://docker.com)

A **production-grade, modular LLM/RAG platform** with fine-tuning, vector search, guardrails, evaluation, and scalable serving. Designed to integrate seamlessly with existing ML platforms (Feature Store, MLOps pipelines).

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        LLM/RAG PRODUCTION PLATFORM                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │  Ingestion   │───▶│  Embedding   │───▶│   Vector     │                  │
│  │  Pipeline    │    │  Pipeline    │    │   Store      │                  │
│  │  (Multi-src) │    │  (BGE/E5/    │    │  (Milvus/    │                  │
│  └──────────────┘    │   OpenAI)    │    │   Qdrant)    │                  │
│         │            └──────────────┘    └──────┬───────┘                  │
│         │                   ▲                   │                          │
│         ▼                   │                   ▼                          │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │  Guardrails  │    │   RAG        │    │  Fine-tune   │                  │
│  │  (Input/Out) │    │   Engine     │    │  (LoRA/QLoRA)│                  │
│  └──────────────┘    │  (Hybrid     │    │  (Unsloth/   │                  │
│                      │   Search)    │    │   PEFT)      │                  │
│         ▲            └──────┬───────┘    └──────┬───────┘                  │
│         │                   │                   │                          │
│         ▼                   ▼                   ▼                          │
│  ┌──────────────────────────────────────────────────────────────┐          │
│  │                    EVALUATION & OBSERVABILITY                 │          │
│  │  RAGAS • DeepEval • LangSmith • Prometheus • Grafana         │          │
│  └──────────────────────────────────────────────────────────────┘          │
│                                    │                                       │
│                                    ▼                                       │
│  ┌──────────────────────────────────────────────────────────────┐          │
│  │                      SERVING LAYER                            │          │
│  │  vLLM / TGI / Triton Inference Server + FastAPI Gateway      │          │
│  └──────────────────────────────────────────────────────────────┘          │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## ✨ Features

### 🔄 Data Ingestion
- **Multi-source**: PDF, DOCX, HTML, Markdown, Notion, Confluence, Web, Databases
- **Incremental updates**: Change detection, deduplication
- **Chunking strategies**: Recursive, Semantic, Markdown-aware, Code-aware
- **Metadata enrichment**: Entity extraction, timestamps, source tracking

### 🧠 Embedding Pipeline
- **Multiple models**: BGE-M3, E5-Mistral, OpenAI text-embedding-3, Cohere, Instructor
- **Batch + Streaming**: Async batch processing, real-time embedding
- **Dimension reduction**: PCA, UMAP for visualization
- **Caching**: Redis-backed embedding cache

### 🗄️ Vector Store
- **Primary**: Milvus (distributed, scalable) / Qdrant (simpler, Rust)
- **Hybrid Search**: Dense + Sparse (BM25) + Metadata filtering
- **Multi-tenancy**: Namespace isolation, RBAC
- **Backup/Restore**: S3/GCS snapshots

### 🛡️ Guardrails
- **Input**: PII detection, Prompt injection, Toxicity, Off-topic
- **Output**: Hallucination detection, Factual consistency, Format validation
- **Custom rules**: Regex, Schema (JSON/XML), Business logic
- **Latency**: <50ms p99 for guardrail checks

### 🔍 RAG Engine
- **Retrieval**: Hybrid (Vector + BM25 + KG), Re-ranking (Cross-encoder), MMR
- **Generation**: Streaming, Citations, Structured output (JSON/Function calling)
- **Advanced**: Query rewriting, Multi-hop, Recursive retrieval, Graph RAG
- **Context**: Dynamic window, Long-context (128k+), Compression

### 🎯 Fine-tuning
- **Methods**: LoRA, QLoRA, DoRA, Full (FSDP/DeepSpeed)
- **Frameworks**: Unsloth, PEFT, Axolotl, LLaMA-Factory
- **Data**: Synthetic generation, Preference pairs (DPO/ORPO), RLAIF
- **Tracking**: MLflow/W&B integration, Model cards

### 📊 Evaluation
- **RAG Metrics**: Faithfulness, Answer Relevancy, Context Precision/Recall, RAGAS
- **Generation**: BLEU, ROUGE, BERTScore, G-Eval, Prometheus
- **Safety**: Toxicity, Bias, PII leakage, Jailbreak success rate
- **Regression**: Golden set, A/B testing, Canary deployment

### 🚀 Serving
- **Engines**: vLLM (high throughput), TGI (production), Triton (multi-model)
- **API**: OpenAI-compatible, Streaming, Function calling, Batch
- **Gateway**: Rate limiting, Auth, Routing, Load balancing
- **Observability**: Prometheus metrics, Distributed tracing, Logs

## 📁 Project Structure

```
llm-rag-platform/
├── .github/
│   ├── workflows/
│   │   ├── ci.yml              # CI pipeline
│   │   ├── cd.yml              # CD pipeline
│   │   ├── eval.yml            # Evaluation pipeline
│   │   └── fine-tune.yml       # Fine-tuning pipeline
│   └── dependabot.yml
├── argocd/                      # GitOps deployment (optional)
├── config/
│   ├── base.yaml               # Base configuration
│   ├── ingestion.yaml          # Ingestion config
│   ├── embedding.yaml          # Embedding config
│   ├── vector_store.yaml       # Vector store config
│   ├── guardrails.yaml         # Guardrails config
│   ├── rag.yaml                # RAG engine config
│   ├── fine_tune.yaml          # Fine-tuning config
│   ├── evaluation.yaml         # Evaluation config
│   └── serving.yaml            # Serving config
├── docker/
│   ├── Dockerfile.ingestion
│   ├── Dockerfile.embedding
│   ├── Dockerfile.rag
│   ├── Dockerfile.fine_tune
│   ├── Dockerfile.eval
│   ├── Dockerfile.serve
│   ├── Dockerfile.base
│   └── docker-compose.yml
├── helm/
│   └── llm-rag-platform/       # Helm chart for K8s
├── k8s/
│   ├── base/
│   └── overlays/
│       ├── dev/
│       ├── staging/
│       └── prod/
├── monitoring/
│   ├── prometheus/
│   │   ├── prometheus.yml
│   │   └── rules/
│   ├── grafana/
│   │   ├── dashboards/
│   │   └── datasources/
│   └── alertmanager/
├── notebooks/                   # Exploration & prototyping
├── scripts/
│   ├── setup.sh
│   ├── ingest_data.py
│   ├── generate_embeddings.py
│   ├── run_rag.py
│   ├── fine_tune.py
│   ├── evaluate.py
│   ├── serve.py
│   └── benchmark.py
├── src/
│   └── llm_rag_platform/
│       ├── __init__.py
│       ├── config.py
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── pdf.py
│       │   ├── html.py
│       │   ├── markdown.py
│       │   ├── database.py
│       │   ├── web.py
│       │   ├── chunker.py
│       │   ├── metadata.py
│       │   └── pipeline.py
│       ├── embedding/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── bge.py
│       │   ├── e5.py
│       │   ├── openai.py
│       │   ├── cohere.py
│       │   ├── instructor.py
│       │   ├── cache.py
│       │   └── pipeline.py
│       ├── vector_store/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── milvus.py
│       │   ├── qdrant.py
│       │   ├── pinecone.py
│       │   ├── hybrid.py
│       │   └── manager.py
│       ├── guardrails/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── pii.py
│       │   ├── injection.py
│       │   ├── toxicity.py
│       │   ├── hallucination.py
│       │   ├── schema.py
│       │   └── pipeline.py
│       ├── rag/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── retriever.py
│       │   ├── reranker.py
│       │   ├── generator.py
│       │   ├── query_rewriter.py
│       │   ├── multi_hop.py
│       │   ├── graph_rag.py
│       │   └── pipeline.py
│       ├── fine_tune/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── lora.py
│       │   ├── qlora.py
│       │   ├── dora.py
│       │   ├── data_prep.py
│       │   ├── trainer.py
│       │   └── unsloth_trainer.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── ragas_eval.py
│       │   ├── deepeval_eval.py
│       │   ├── generation_eval.py
│       │   ├── safety_eval.py
│       │   ├── regression.py
│       │   └── runner.py
│       ├── serving/
│       │   ├── __init__.py
│       │   ├── gateway.py
│       │   ├── vllm_engine.py
│       │   ├── tgi_engine.py
│       │   ├── triton_engine.py
│       │   ├── openai_compat.py
│       │   ├── auth.py
│       │   ├── rate_limit.py
│       │   └── middleware.py
│       ├── monitoring/
│       │   ├── __init__.py
│       │   ├── metrics.py
│       │   ├── tracing.py
│       │   ├── logging.py
│       │   └── alerting.py
│       ├── utils/
│       │   ├── __init__.py
│       │   ├── helpers.py
│       │   ├── decorators.py
│       │   └── validators.py
│       └── cli/
│           ├── __init__.py
│           ├── main.py
│           ├── ingest.py
│           ├── embed.py
│           ├── rag.py
│           ├── fine_tune.py
│           ├── eval.py
│           └── serve.py
├── tests/
│   ├── unit/
│   │   ├── test_ingestion.py
│   │   ├── test_embedding.py
│   │   ├── test_vector_store.py
│   │   ├── test_guardrails.py
│   │   ├── test_rag.py
│   │   ├── test_fine_tune.py
│   │   ├── test_evaluation.py
│   │   └── test_serving.py
│   ├── integration/
│   │   ├── test_ingestion_pipeline.py
│   │   ├── test_rag_pipeline.py
│   │   └── test_fine_tune_pipeline.py
│   ├── e2e/
│   │   └── test_full_pipeline.py
│   ├── fixtures/
│   └── conftest.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── eval/
├── models/
│   ├── checkpoints/
│   ├── adapters/
│   └── registry/
├── docs/
│   ├── architecture.md
│   ├── getting_started.md
│   ├── configuration.md
│   ├── ingestion.md
│   ├── embedding.md
│   ├── vector_store.md
│   ├── guardrails.md
│   ├── rag.md
│   ├── fine_tuning.md
│   ├── evaluation.md
│   ├── serving.md
│   ├── deployment.md
│   ├── monitoring.md
│   └── api_reference.md
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── requirements-gpu.txt
├── Makefile
├── LICENSE
└── README.md
```

## ⚡ Quick Start

### Prerequisites
- Python 3.11+
- Docker & Docker Compose
- GPU (recommended for embedding/fine-tuning/serving)
- 32GB+ RAM for local development

### 1. Clone & Setup

```bash
git clone https://github.com/alirezahs81/llm-rag-platform.git
cd llm-rag-platform

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Copy and configure environment
cp .env.example .env
# Edit .env with your API keys and settings
```

### 2. Start Infrastructure (Docker Compose)

```bash
# Start vector store, Redis, monitoring stack
docker-compose -f docker/docker-compose.yml up -d

# Services:
# - Milvus: http://localhost:19530
# - Qdrant: http://localhost:6333
# - Redis: localhost:6379
# - Prometheus: http://localhost:9090
# - Grafana: http://localhost:3000 (admin/admin)
# - MinIO: http://localhost:9001 (minioadmin/minioadmin)
```

### 3. Ingest Data

```bash
# Using CLI
python -m llm_rag_platform.cli ingest \
    --source ./data/raw \
    --collection my_docs \
    --chunk-strategy semantic

# Or programmatically
from llm_rag_platform.ingestion.pipeline import IngestionPipeline

pipeline = IngestionPipeline(config)
await pipeline.run(source_path="./data/raw", collection="my_docs")
```

### 4. Generate Embeddings

```bash
# Batch embedding
python -m llm_rag_platform.cli embed \
    --collection my_docs \
    --model bge-m3 \
    --batch-size 32
```

### 5. Run RAG Query

```bash
# CLI
python -m llm_rag_platform.cli rag \
    --question "What is the company's refund policy?" \
    --collection my_docs \
    --top-k 5 \
    --rerank

# API
curl -X POST http://localhost:8000/v1/rag/query \
    -H "Content-Type: application/json" \
    -d '{"question": "What is the refund policy?", "collection": "my_docs"}'
```

### 6. Fine-tune Model

```bash
# LoRA fine-tuning
python -m llm_rag_platform.cli fine-tune \
    --base-model meta-llama/Llama-3.1-8B-Instruct \
    --dataset ./data/eval/train.jsonl \
    --method lora \
    --lora-r 16 \
    --lora-alpha 32 \
    --epochs 3 \
    --output ./models/adapters/my-lora
```

### 7. Evaluate

```bash
# RAG evaluation
python -m llm_rag_platform.cli eval \
    --dataset ./data/eval/rag_test.jsonl \
    --metrics ragas,deepeval \
    --output ./reports/eval_report.html

# Safety evaluation
python -m llm_rag_platform.cli eval \
    --dataset ./data/eval/safety_test.jsonl \
    --metrics safety
```

### 8. Start Serving

```bash
# Development
python -m llm_rag_platform.cli serve --reload

# Production (vLLM)
docker-compose -f docker/docker-compose.yml --profile serve up -d vllm

# Or with Triton
docker-compose -f docker/docker-compose.yml --profile serve up -d triton
```

## 🔧 Configuration

All configuration is managed via YAML files in `config/` with environment variable overrides.

### Key Configuration Files

| File | Purpose |
|------|---------|
| `config/base.yaml` | Global settings, logging, paths |
| `config/ingestion.yaml` | Chunking, sources, metadata |
| `config/embedding.yaml` | Model, batch size, cache, device |
| `config/vector_store.yaml` | Milvus/Qdrant connection, index params |
| `config/guardrails.yaml` | Rules, thresholds, actions |
| `config/rag.yaml` | Retrieval, reranking, generation |
| `config/fine_tune.yaml` | LoRA/QLoRA params, training args |
| `config/evaluation.yaml` | Metrics, datasets, thresholds |
| `config/serving.yaml` | Engine, auth, rate limits, scaling |

### Environment Variables

```bash
# API Keys
OPENAI_API_KEY=sk-...
COHERE_API_KEY=...
ANTHROPIC_API_KEY=...
HUGGINGFACE_TOKEN=...

# Vector Store
MILVUS_URI=http://localhost:19530
MILVUS_TOKEN=...
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=...

# Monitoring
GRAFANA_PASSWORD=...
SLACK_WEBHOOK_URL=...
LANGSMITH_API_KEY=...
MLFLOW_TRACKING_URI=http://localhost:5000

# Serving
SERVING_ENGINE=vllm  # vllm, tgi, triton
MODEL_PATH=/models/adapters/my-lora
VLLM_TENSOR_PARALLEL_SIZE=1
```

## 🧪 Testing

```bash
# Unit tests
pytest tests/unit -v

# Integration tests
pytest tests/integration -v

# E2E tests (requires infrastructure)
pytest tests/e2e -v

# Coverage
pytest --cov=src/llm_rag_platform --cov-report=html

# Specific test
pytest tests/unit/test_rag.py::TestRetriever::test_hybrid_search -v
```

## 📊 Monitoring & Observability

### Prometheus Metrics
- **Ingestion**: `documents_processed`, `chunks_created`, `ingestion_latency`
- **Embedding**: `embeddings_generated`, `embedding_latency`, `cache_hit_rate`
- **Vector Store**: `vectors_upserted`, `search_latency`, `index_size`
- **RAG**: `queries_total`, `retrieval_latency`, `generation_latency`, `tokens_generated`
- **Guardrails**: `guardrail_checks`, `violations_detected`, `guardrail_latency`
- **Serving**: `requests_total`, `request_latency`, `queue_size`, `gpu_utilization`

### Grafana Dashboards
- **Overview**: System health, throughput, latency percentiles
- **RAG Quality**: Faithfulness, relevancy, precision/recall trends
- **Cost**: Token usage, GPU hours, API costs
- **Safety**: Violation rates, blocked requests

### Alerting Rules
- High latency (p99 > 5s)
- Low cache hit rate (< 50%)
- High guardrail violation rate
- GPU OOM / Memory pressure
- Vector store index build failures

## 🚢 Deployment

### Docker Compose (Single Node)
```bash
docker-compose -f docker/docker-compose.yml up -d
```

### Kubernetes (Helm)
```bash
# Install dependencies
helm repo add milvus https://milvus-io.github.io/milvus-helm/
helm repo add qdrant https://qdrant.github.io/qdrant-helm/

# Install platform
helm install llm-rag-platform ./helm/llm-rag-platform \
    -n llm-rag-platform --create-namespace \
    -f ./helm/llm-rag-platform/values-prod.yaml
```

### ArgoCD (GitOps)
```bash
kubectl apply -f argocd/applications/
```

## 🔗 Integration with Existing ML Platform

This platform is designed to work **alongside** your existing projects:

| Existing Project | Integration Point |
|-----------------|-------------------|
| **energy-forecasting Feature Store** | Structured features → RAG context enrichment |
| **mlops-retraining-pipeline** | Fine-tuning jobs orchestrated via Airflow/Argo |
| **gitops-ml-platform** | Shared K8s infra, monitoring, GitOps |

### Example: Feature Store + RAG
```python
from energy_forecasting.feature_store.core import get_feature_store
from llm_rag_platform.rag.pipeline import RAGPipeline

# Get structured features from Feature Store
fs = get_feature_store()
features = await fs.get_single_feature_vector(
    "energy_forecasting_v1",
    {"household_id": "h1", "timestamp": datetime.now()}
)

# Enrich RAG context with structured data
rag = RAGPipeline(config)
response = await rag.query(
    question="Predict energy usage for this household",
    structured_context=features  # Injected into prompt
)
```

## 📚 Documentation

| Doc | Description |
|-----|-------------|
| [Getting Started](docs/getting_started.md) | Installation, first steps |
| [Architecture](docs/architecture.md) | System design, data flows |
| [Configuration](docs/configuration.md) | All config options |
| [Ingestion](docs/ingestion.md) | Sources, chunking, metadata |
| [Embedding](docs/embedding.md) | Models, caching, optimization |
| [Vector Store](docs/vector_store.md) | Milvus/Qdrant, hybrid search |
| [Guardrails](docs/guardrails.md) | Rules, custom guards |
| [RAG](docs/rag.md) | Retrieval, reranking, generation |
| [Fine-tuning](docs/fine_tuning.md) | LoRA/QLoRA, data prep, tracking |
| [Evaluation](docs/evaluation.md) | RAGAS, DeepEval, safety, regression |
| [Serving](docs/serving.md) | vLLM, TGI, Triton, gateway |
| [Deployment](docs/deployment.md) | Docker, K8s, Helm, ArgoCD |
| [Monitoring](docs/monitoring.md) | Metrics, dashboards, alerts |
| [API Reference](docs/api_reference.md) | REST API, Python SDK |

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

### Development Guidelines
- Follow `ruff` + `black` + `isort` style
- Add type hints to all public APIs
- Write tests for new features (unit + integration)
- Update documentation
- Run `pre-commit` before pushing

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- **LangChain/LlamaIndex** - RAG orchestration
- **Milvus/Qdrant** - Vector databases
- **vLLM/TGI/Triton** - High-performance serving
- **Unsloth/PEFT** - Efficient fine-tuning
- **RAGAS/DeepEval** - Evaluation frameworks
- **Hugging Face** - Models, datasets, transformers

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/alirezahs81/llm-rag-platform/issues)
- **Discussions**: [GitHub Discussions](https://github.com/alirezahs81/llm-rag-platform/discussions)
- **Security**: security@alirezahs81.github.io

---

**Built with ❤️ for production LLM/RAG applications**