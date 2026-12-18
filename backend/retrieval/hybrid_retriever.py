"""Hybrid retrieval with dense and BM25 rankings fused by weighted RRF."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from backend.embeddings.embedder import Embedder
from backend.ingestion.chunker import TextChunk
from backend.retrieval.bm25_retriever import BM25Retriever
from backend.retrieval.vector_store import ChromaVectorStore


class RetrievedChunk(BaseModel):
    """Retrieved chunk annotated with dense, BM25, RRF, and rerank scores."""

    chunk: TextChunk
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_rank: int | None = None
    used_in_context: bool = False


class HybridRetriever:
    """Combine ChromaDB semantic and BM25 keyword search using weighted RRF."""

    def __init__(
        self,
        *,
        rrf_k: int = 60,
        weight_dense: float = 0.55,
        weight_bm25: float = 0.45,
        embedder: Embedder | None = None,
        vector_store: ChromaVectorStore | None = None,
        bm25_retriever: BM25Retriever | None = None,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least one.")
        if weight_dense < 0 or weight_bm25 < 0 or weight_dense + weight_bm25 <= 0:
            raise ValueError("RRF weights must be non-negative and not both zero.")
        self.rrf_k = rrf_k
        self.weight_dense = weight_dense
        self.weight_bm25 = weight_bm25
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever

    def retrieve(
        self,
        query: str,
        *,
        top_k_dense: int = 20,
        top_k_bm25: int = 20,
        top_n: int = 15,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve from both indexes and return their weighted RRF ordering."""
        ranked, _ = self.retrieve_with_diagnostics(
            query,
            top_k_dense=top_k_dense,
            top_k_bm25=top_k_bm25,
            top_n=top_n,
            doc_ids=doc_ids,
        )
        return ranked

    def retrieve_with_diagnostics(
        self,
        query: str,
        *,
        top_k_dense: int = 20,
        top_k_bm25: int = 20,
        top_n: int = 15,
        doc_ids: list[str] | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, int]]:
        """Return fused results and branch counts for retrieval diagnostics."""
        if not query.strip():
            raise ValueError("Query text must not be empty.")
        if top_k_dense < 1 or top_k_bm25 < 1 or top_n < 1:
            raise ValueError("Retrieval limits must be at least one.")
        if self.embedder is None or self.vector_store is None or self.bm25_retriever is None:
            raise RuntimeError(
                "HybridRetriever requires an embedder, vector store, and BM25 index."
            )

        dense_results = self.vector_store.query(
            self.embedder.embed_query(query),
            top_k=top_k_dense,
            doc_ids=doc_ids,
        )
        lexical_results = self.bm25_retriever.search(
            query,
            top_k=top_k_bm25,
            doc_ids=doc_ids,
        )

        fused: dict[str, dict[str, Any]] = {}
        self._merge_ranked_results(
            fused,
            dense_results,
            score_key="dense_score",
            rank_key="dense_rank",
            weight=self.weight_dense,
        )
        self._merge_ranked_results(
            fused,
            lexical_results,
            score_key="bm25_score",
            rank_key="bm25_rank",
            weight=self.weight_bm25,
        )

        ranked = sorted(
            fused.values(),
            key=lambda item: (-item["rrf_score"], item["chunk"].chunk_id),
        )[:top_n]
        return (
            [
                RetrievedChunk(
                    **item,
                    final_rank=rank,
                )
                for rank, item in enumerate(ranked, start=1)
            ],
            {
                "dense_result_count": len(dense_results),
                "bm25_result_count": len(lexical_results),
                "hybrid_result_count": len(ranked),
            },
        )

    def _merge_ranked_results(
        self,
        fused: dict[str, dict[str, Any]],
        results: list[dict[str, Any]],
        *,
        score_key: str,
        rank_key: str,
        weight: float,
    ) -> None:
        for rank, result in enumerate(results, start=1):
            chunk = result["chunk"]
            item = fused.setdefault(
                chunk.chunk_id,
                {
                    "chunk": chunk,
                    "dense_score": None,
                    "dense_rank": None,
                    "bm25_score": None,
                    "bm25_rank": None,
                    "rrf_score": 0.0,
                    "rerank_score": None,
                    "used_in_context": False,
                },
            )
            item[score_key] = float(result["score"])
            item[rank_key] = rank
            item["rrf_score"] += weight / (self.rrf_k + rank)
