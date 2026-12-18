"""SentenceTransformer dense embedding module.

Provides the interface for batch-encoding document chunks and search queries
into normalized dense vectors for semantic retrieval in ChromaDB.
"""

from __future__ import annotations

import math
from typing import Any


class Embedder:
    """Generates normalized dense vector embeddings using Sentence Transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        device: str = "auto",
        batch_size: int = 32,
        hf_token: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.hf_token = hf_token
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.model_name,
                device=None if self.device == "auto" else self.device,
                token=self.hf_token,
            )
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate finite, normalized dense embeddings for a text batch."""
        if any(not text.strip() for text in texts):
            raise ValueError("Cannot embed empty text.")
        if not texts:
            return []

        encoded = self._get_model().encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = [[float(value) for value in row] for row in encoded]
        if len(vectors) != len(texts) or not vectors or not vectors[0]:
            raise ValueError("The embedding model returned an unexpected number of vectors.")
        dimension = len(vectors[0])
        if any(
            len(vector) != dimension or not all(math.isfinite(value) for value in vector)
            for vector in vectors
        ):
            raise ValueError("The embedding model returned malformed vectors.")
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Generate one normalized dense vector for a non-empty search query."""
        if not query.strip():
            raise ValueError("Query text must not be empty.")
        return self.embed_texts([query])[0]
