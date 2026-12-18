"""Lazy-loaded cross-encoder scoring for hybrid retrieval candidates."""

from __future__ import annotations

import math
from typing import Any

from backend.retrieval.hybrid_retriever import RetrievedChunk


class CrossEncoderReranker:
    """Rerank candidates by the cross-encoder relevance score."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device: str = "auto",
        hf_token: str | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.hf_token = hf_token
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                device=None if self.device == "auto" else self.device,
                token=self.hf_token,
            )
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score query/chunk pairs and return the highest-scoring candidates."""
        if top_k < 1:
            raise ValueError("top_k must be at least one.")
        if not query.strip():
            raise ValueError("Query text must not be empty.")
        if not candidates:
            return []

        scores = self._get_model().predict(
            [(query, candidate.chunk.text) for candidate in candidates],
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if len(scores) != len(candidates):
            raise ValueError("The cross-encoder returned an unexpected number of scores.")
        ranked = sorted(
            zip(candidates, scores, strict=True),
            key=lambda item: -float(item[1]),
        )[:top_k]
        results: list[RetrievedChunk] = []
        for rank, (candidate, raw_score) in enumerate(ranked, start=1):
            score = float(raw_score)
            if not math.isfinite(score):
                raise ValueError("The cross-encoder returned a non-finite score.")
            results.append(
                candidate.model_copy(
                    update={
                        "rerank_score": score,
                        "final_rank": rank,
                        "used_in_context": True,
                    }
                )
            )
        return results
