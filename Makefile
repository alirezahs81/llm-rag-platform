# Makefile for LLM/RAG Platform
# Usage: make <target>

.PHONY: help install install-dev install-gpu test test-unit test-integration test-e2e lint format type-check security docker-build docker-push docker-run clean

# Default target
.DEFAULT_GOAL := help

# Variables
PYTHON := python3.11
POETRY := poetry
DOCKER := docker
COMPOSE := docker-compose
PROJECT_NAME := llm-rag-platform
VERSION := $(shell cat pyproject.toml | grep "^version" | cut -d'"' -f2)

help: ## Show this help message
	@echo "LLM/RAG Platform - Available Commands:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

# =============================================================================
# Installation
# =============================================================================
install: ## Install production dependencies
	$(POETRY) install --only main --no-interaction

install-dev: ## Install development dependencies
	$(POETRY) install --with dev --no-interaction

install-gpu: ## Install GPU dependencies
	$(POETRY) install --with gpu --no-interaction

install-all: ## Install all dependencies
	$(POETRY) install --with dev,gpu,serve,docs --no-interaction

# =============================================================================
# Testing
# =============================================================================
test: test-unit ## Run unit tests

test-unit: ## Run unit tests
	$(POETRY) run pytest tests/unit -v --cov=src/llm_rag_platform --cov-report=term-missing

test-integration: ## Run integration tests
	$(POETRY) run pytest tests/integration -v --tb=short

test-e2e: ## Run end-to-end tests
	$(POETRY) run pytest tests/e2e -v --tb=short

test-all: test-unit test-integration test-e2e ## Run all tests

test-watch: ## Run tests in watch mode
	$(POETRY) run pytest-watch tests/

# =============================================================================
# Code Quality
# =============================================================================
lint: ## Run all linters
	$(POETRY) run ruff check src/ tests/
	$(POETRY) run black --check src/ tests/
	$(POETRY) run isort --check-only src/ tests/
	$(POETRY) run mypy src/

format: ## Format code
	$(POETRY) run ruff check --fix src/ tests/
	$(POETRY) run black src/ tests/
	$(POETRY) run isort src/ tests/

type-check: ## Run type checking
	$(POETRY) run mypy src/

security: ## Run security checks
	$(POETRY) run bandit -r src/ -f json -o bandit-report.json || true
	$(POETRY) run safety check --json --output safety-report.json || true

# =============================================================================
# Pre-commit
# =============================================================================
pre-commit-install: ## Install pre-commit hooks
	$(POETRY) run pre-commit install

pre-commit-run: ## Run pre-commit on all files
	$(POETRY) run pre-commit run --all-files

# =============================================================================
# Testing with Coverage
# =============================================================================
coverage: ## Run tests with coverage
	$(POETRY) run pytest --cov=src/llm_rag_platform --cov-report=html --cov-report=term-missing --cov-report=xml

coverage-open: coverage ## Open coverage report in browser
	@open htmlcov/index.html

# =============================================================================
# Documentation
# =============================================================================
docs-build: ## Build documentation
	$(POETRY) run mkdocs build

docs-serve: ## Serve documentation locally
	$(POETRY) run mkdocs serve

docs-deploy: ## Deploy documentation to GitHub Pages
	$(POETRY) run mkdocs gh-deploy --force

# =============================================================================
# Docker
# =============================================================================
docker-build-base: ## Build base Docker image
	$(DOCKER) build -t $(PROJECT_NAME)-base:$(VERSION) -f docker/Dockerfile.base .

docker-build-serve: ## Build serving Docker image
	$(DOCKER) build -t $(PROJECT_NAME)-serve:$(VERSION) -f docker/Dockerfile.serve .

docker-build-all: docker-build-base docker-build-serve ## Build all Docker images

docker-push-base: ## Push base image to registry
	$(DOCKER) push $(REGISTRY)/$(PROJECT_NAME)-base:$(VERSION)

docker-push-serve: ## Push serve image to registry
	$(DOCKER) push $(REGISTRY)/$(PROJECT_NAME)-serve:$(VERSION)

docker-push-all: docker-push-base docker-push-serve ## Push all images

docker-run: ## Run with docker-compose
	$(COMPOSE) -f docker/docker-compose.yml up -d

docker-run-dev: ## Run development environment
	$(COMPOSE) -f docker/docker-compose.yml --profile dev up -d

docker-run-serve: ## Run serving stack
	$(COMPOSE) -f docker/docker-compose.yml --profile serve up -d

docker-stop: ## Stop all containers
	$(COMPOSE) -f docker/docker-compose.yml down

docker-logs: ## View logs
	$(COMPOSE) -f docker/docker-compose.yml logs -f

docker-clean: ## Clean up Docker resources
	$(COMPOSE) -f docker/docker-compose.yml down -v --remove-orphans
	$(DOCKER) system prune -f

# =============================================================================
# Database / Vector Store Management
# =============================================================================
milvus-start: ## Start Milvus
	$(COMPOSE) -f docker/docker-compose.yml up -d milvus etcd minio

milvus-stop: ## Stop Milvus
	$(COMPOSE) -f docker/docker-compose.yml stop milvus etcd minio

qdrant-start: ## Start Qdrant
	$(COMPOSE) -f docker/docker-compose.yml up -d qdrant

qdrant-stop: ## Stop Qdrant
	$(COMPOSE) -f docker/docker-compose.yml stop qdrant

redis-start: ## Start Redis
	$(COMPOSE) -f docker/docker-compose.yml up -d redis

redis-stop: ## Stop Redis
	$(COMPOSE) -f docker/docker-compose.yml stop redis

# =============================================================================
# Monitoring
# =============================================================================
monitoring-start: ## Start monitoring stack
	$(COMPOSE) -f docker/docker-compose.yml up -d prometheus grafana alertmanager

monitoring-stop: ## Stop monitoring stack
	$(COMPOSE) -f docker/docker-compose.yml stop prometheus grafana alertmanager

# =============================================================================
# MLflow
# =============================================================================
mlflow-start: ## Start MLflow
	$(COMPOSE) -f docker/docker-compose.yml up -d mlflow

mlflow-stop: ## Stop MLflow
	$(COMPOSE) -f docker/docker-compose.yml stop mlflow

# =============================================================================
# Development
# =============================================================================
dev-setup: install-dev pre-commit-install ## Set up development environment
	@echo "Development environment ready!"

dev-shell: ## Start development shell
	$(COMPOSE) -f docker/docker-compose.yml --profile dev run --rm dev bash

jupyter: ## Start Jupyter notebook
	$(COMPOSE) -f docker/docker-compose.yml --profile dev run --rm -p 8888:8888 dev jupyter notebook --ip=0.0.0.0 --no-browser --allow-root

# =============================================================================
# CLI Commands
# =============================================================================
cli-ingest: ## Ingest documents (usage: make cli-ingest SOURCE=path/to/data)
	$(POETRY) run python -m llm_rag_platform.cli.main ingest --source $(SOURCE) --collection $(COLLECTION)

cli-embed: ## Generate embeddings
	$(POETRY) run python -m llm_rag_platform.cli.main embed --collection $(COLLECTION)

cli-rag: ## Query RAG pipeline
	$(POETRY) run python -m llm_rag_platform.cli.main rag --question "$(QUESTION)"

cli-fine-tune: ## Fine-tune model
	$(POETRY) run python -m llm_rag_platform.cli.main fine-tune --base-model $(MODEL) --train-file $(TRAIN_FILE) --output-dir $(OUTPUT_DIR)

cli-eval: ## Run evaluation
	$(POETRY) run python -m llm_rag_platform.cli.main eval --suite standard

cli-serve: ## Start API server
	$(POETRY) run python -m llm_rag_platform.cli.main serve

cli-health: ## Check health
	$(POETRY) run python -m llm_rag_platform.cli.main health

# =============================================================================
# Fine-tuning
# =============================================================================
fine-tune: ## Run fine-tuning (usage: make fine-tune MODEL=meta-llama/Llama-3.1-8B-Instruct)
	$(POETRY) run python -m llm_rag_platform.cli.main fine-tune --base-model $(MODEL) --train-file $(TRAIN_FILE) --val-file $(VAL_FILE) --output-dir $(OUTPUT_DIR)

# =============================================================================
# Evaluation
# =============================================================================
eval-quick: ## Run quick evaluation
	$(POETRY) run python -m llm_rag_platform.cli.main eval --suite quick

eval-standard: ## Run standard evaluation
	$(POETRY) run python -m llm_rag_platform.cli.main eval --suite standard

eval-comprehensive: ## Run comprehensive evaluation
	$(POETRY) run python -m llm_rag_platform.cli.main eval --suite comprehensive

eval-safety: ## Run safety evaluation
	$(POETRY) run python -m llm_rag_platform.cli.main eval --suite safety

# =============================================================================
# Serving
# =============================================================================
serve: ## Start API server
	$(POETRY) run python -m llm_rag_platform.cli.main serve --host 0.0.0.0 --port 8000

serve-reload: ## Start API server with auto-reload
	$(POETRY) run python -m llm_rag_platform.cli.main serve --host 0.0.0.0 --port 8000 --reload

serve-docker: ## Serve using Docker
	$(COMPOSE) -f docker/docker-compose.yml --profile serve up -d

# =============================================================================
# Cleanup
# =============================================================================
clean: ## Clean up build artifacts
	rm -rf build/ dist/ *.egg-info .eggs/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.pyd" -delete
	find . -type f -name "*.so" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name "*.dist-info" -exec rm -rf {} +
	rm -rf .coverage coverage.xml htmlcov/ .pytest_cache/ .mypy_cache/ .ruff_cache/
	rm -rf .tox/ .nox/ build/ dist/ *.egg-info/

clean-all: clean docker-clean ## Clean everything including Docker
	rm -rf .venv/ .poetry/ poetry.lock
	rm -rf logs/ data/ models/ cache/ reports/
	rm -rf .mypy_cache/ .pytest_cache/ .ruff_cache/

# =============================================================================
# Release
# =============================================================================
version-patch: ## Bump patch version
	$(POETRY) version patch

version-minor: ## Bump minor version
	$(POETRY) version minor

version-major: ## Bump major version
	$(POETRY) version major

release: ## Create release
	@echo "Creating release $(VERSION)..."
	git tag -a v$(VERSION) -m "Release v$(VERSION)"
	git push origin v$(VERSION)
	$(MAKE) docker-build-all docker-push-all

# =============================================================================
# CI/CD Helpers
# =============================================================================
ci-lint: lint ## Run CI linting
ci-test: test ## Run CI tests
ci-build: docker-build-all ## Build Docker images for CI
ci-push: docker-push-all ## Push Docker images for CI
ci-all: ci-lint ci-test ci-build ## Run all CI steps

# =============================================================================
# Kubernetes
# =============================================================================
k8s-apply-staging: ## Apply Kubernetes manifests for staging
	kubectl apply -f k8s/overlays/staging/

k8s-apply-prod: ## Apply Kubernetes manifests for production
	kubectl apply -f k8s/overlays/prod/

k8s-delete-staging: ## Delete Kubernetes resources for staging
	kubectl delete -f k8s/overlays/staging/

k8s-delete-prod: ## Delete Kubernetes resources for production
	kubectl delete -f k8s/overlays/prod/

k8s-logs-api: ## View API logs in Kubernetes
	kubectl logs -l app=llm-rag-api -f

# =============================================================================
# Helpers
# =============================================================================
check-env: ## Check environment variables
	@echo "Checking required environment variables..."
	@test -n "$(OPENAI_API_KEY)" || (echo "OPENAI_API_KEY not set" && exit 1)
	@test -n "$(ANTHROPIC_API_KEY)" || (echo "ANTHROPIC_API_KEY not set" && exit 1)
	@echo "All required environment variables are set!"

generate-secret: ## Generate a secure secret key
	@python -c "import secrets; print(secrets.token_urlsafe(32))"

check-deps: ## Check for outdated dependencies
	$(POETRY) show --outdated

update-deps: ## Update dependencies
	$(POETRY) update

lock-deps: ## Lock dependencies
	$(POETRY) lock --no-update