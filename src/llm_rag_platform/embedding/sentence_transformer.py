"""Lightweight multilingual sentence-transformer embeddings.

The model is loaded lazily so importing the package does not require PyTorch.
"""
from __future__ import annotations

from collections.abc import Sequence


class SentenceTransformerEmbedder:
    """Create normalized dense embeddings with Sentence Transformers."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name must not be empty")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Sentence Transformers is required for embeddings. "
                    'Install it with: pip install -e ".[rag]"'
                ) from exc

            kwargs = {}
            if self.device:
                kwargs["device"] = self.device
            self._model = SentenceTransformer(self.model_name, **kwargs)
        return self._model

    def _encode(self, texts: Sequence[str], *, is_query: bool) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("All input texts must be non-empty strings")

        is_e5 = "e5" in self.model_name.lower()
        prefix = "query: " if is_query else "passage: "
        prepared = [prefix + text for text in texts] if is_e5 else list(texts)

        vectors = self._load_model().encode(
            prepared,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in row] for row in vectors]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document passages."""
        return self._encode(texts, is_query=False)

    def embed_query(self, query: str) -> list[float]:
        """Embed one search query."""
        if not query.strip():
            raise ValueError("query must not be empty")
        return self._encode([query], is_query=True)[0]
