"""Ground-truth retrieval evaluation and per-case scorecards."""

from __future__ import annotations

import math
import time
import uuid

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.ingestion.chunker import TextChunk
from backend.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk
from backend.retrieval.reranker import CrossEncoderReranker
from database.sqlite_manager import SQLiteManager

DEFAULT_STRATEGIES = ["dense", "bm25", "hybrid", "hybrid_rerank"]


class EvalCase(BaseModel):
    """Single evaluation question with explicit retrieval ground truth."""

    question: str
    expected_doc_id: str | None = None
    expected_filename: str | None = None
    expected_page: int | None = Field(default=None, ge=1)
    reference_answer: str | None = None
    expected_keywords: list[str] = Field(default_factory=list)

    @field_validator("question")
    @classmethod
    def question_must_not_be_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Evaluation questions must not be empty.")
        return value.strip()

    @field_validator("expected_doc_id", "expected_filename", "reference_answer")
    @classmethod
    def normalize_optional_text(cls, value: str | None) -> str | None:
        return value.strip() if value and value.strip() else None

    @field_validator("expected_keywords")
    @classmethod
    def normalize_keywords(cls, values: list[str]) -> list[str]:
        return [value.strip() for value in values if value.strip()]

    @model_validator(mode="after")
    def requires_retrieval_ground_truth(self) -> EvalCase:
        if not (
            self.expected_doc_id
            or self.expected_filename
            or self.expected_page is not None
            or self.expected_keywords
        ):
            raise ValueError("Each benchmark case needs an expected document, page, or keyword.")
        return self


class EvalMetrics(BaseModel):
    """Aggregated IR metrics for one actual retrieval strategy."""

    strategy: str
    recall_at_k: float = 0.0
    precision_at_k: float = 0.0
    mrr: float = 0.0
    ndcg_at_k: float = 0.0
    citation_accuracy: float | None = None
    faithfulness_score: float | None = None
    avg_latency_ms: float = 0.0
    case_count: int = 0


class EvalCaseResult(BaseModel):
    """Measured ranked results for one benchmark case and strategy."""

    question: str
    strategy: str
    relevant_chunk_count: int
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    latency_ms: float
    retrieved: list[dict[str, object]]


class EvaluationReport(BaseModel):
    """Complete benchmark output ready for display and persistent storage."""

    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    dataset_name: str
    top_k: int
    strategies: list[str]
    summary_metrics: list[EvalMetrics]
    case_results: list[EvalCaseResult]


class RAGEvaluator:
    """Compute real Recall@K, Precision@K, MRR, and nDCG@K from retrieved chunks."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        database: SQLiteManager | None = None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.database = database

    def evaluate(
        self,
        cases: list[EvalCase],
        *,
        dataset_name: str,
        strategies: list[str] | None = None,
        top_k: int = 5,
    ) -> EvaluationReport:
        """Run strategies over supplied ground-truth cases; no model-generated labels."""
        if not cases:
            raise ValueError("Upload at least one benchmark case before evaluating.")
        if not dataset_name.strip():
            raise ValueError("dataset_name must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least one.")
        selected = list(DEFAULT_STRATEGIES) if strategies is None else strategies
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("Select one or more unique retrieval strategies.")
        unknown = set(selected) - set(DEFAULT_STRATEGIES)
        if unknown:
            raise ValueError(f"Unknown retrieval strategies: {', '.join(sorted(unknown))}.")

        if self.database is None:
            raise RuntimeError(
                "Evaluation requires the indexed corpus to measure recall accurately."
            )
        self._validate_expected_documents(cases)
        corpus_chunks = self.database.get_chunks()
        if not corpus_chunks:
            raise ValueError("There are no searchable indexed chunks to evaluate.")
        if self.retriever.bm25_retriever is not None:
            self.retriever.bm25_retriever.rebuild(corpus_chunks)

        case_results: list[EvalCaseResult] = []
        for case in cases:
            relevant_chunk_ids = {
                chunk.chunk_id for chunk in corpus_chunks if self._is_relevant(case, chunk)
            }
            if not relevant_chunk_ids:
                raise ValueError(f"Ground truth for '{case.question}' matches no indexed chunks.")
            for strategy in selected:
                started = time.perf_counter()
                retrieved = self._retrieve(case.question, strategy, top_k)
                latency_ms = round((time.perf_counter() - started) * 1000, 1)
                relevance = [
                    item.chunk.chunk_id in relevant_chunk_ids for item in retrieved[:top_k]
                ]
                relevant_ranks = [
                    index for index, is_relevant in enumerate(relevance, start=1) if is_relevant
                ]
                first_rank = relevant_ranks[0] if relevant_ranks else None
                discount_gain = sum(
                    1 / math.log2(rank + 1)
                    for rank, is_relevant in enumerate(relevance, start=1)
                    if is_relevant
                )
                ideal_relevant = min(len(relevant_chunk_ids), top_k)
                ideal_gain = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_relevant + 1))
                case_results.append(
                    EvalCaseResult(
                        question=case.question,
                        strategy=strategy,
                        relevant_chunk_count=len(relevant_chunk_ids),
                        recall_at_k=sum(relevance) / len(relevant_chunk_ids),
                        precision_at_k=sum(relevance) / top_k,
                        reciprocal_rank=1 / first_rank if first_rank else 0.0,
                        ndcg_at_k=discount_gain / ideal_gain,
                        latency_ms=latency_ms,
                        retrieved=[
                            {
                                "chunk_id": item.chunk.chunk_id,
                                "doc_id": item.chunk.doc_id,
                                "filename": item.chunk.filename,
                                "page_start": item.chunk.page_start,
                                "page_end": item.chunk.page_end,
                                "relevant": relevance[index],
                            }
                            for index, item in enumerate(retrieved[:top_k])
                        ],
                    )
                )

        summary_metrics = [self._aggregate(strategy, case_results) for strategy in selected]
        return EvaluationReport(
            dataset_name=dataset_name.strip(),
            top_k=top_k,
            strategies=selected,
            summary_metrics=summary_metrics,
            case_results=case_results,
        )

    def _validate_expected_documents(self, cases: list[EvalCase]) -> None:
        if self.database is None:
            return
        documents = [
            document
            for document in self.database.list_documents()
            if document.get("status") == "indexed"
        ]
        by_id = {str(document["doc_id"]): document for document in documents}
        by_filename: dict[str, list[dict[str, object]]] = {}
        for document in documents:
            by_filename.setdefault(str(document["filename"]).casefold(), []).append(document)
        for case in cases:
            if case.expected_doc_id and case.expected_doc_id not in by_id:
                raise ValueError(f"Expected document ID '{case.expected_doc_id}' is not indexed.")
            matching_documents = documents
            if case.expected_doc_id:
                matching_documents = [by_id[case.expected_doc_id]]
            if case.expected_filename:
                matching_documents = by_filename.get(case.expected_filename.casefold(), [])
                if not matching_documents:
                    raise ValueError(
                        f"Expected filename '{case.expected_filename}' is not indexed."
                    )
                if case.expected_doc_id and all(
                    str(document["doc_id"]) != case.expected_doc_id
                    for document in matching_documents
                ):
                    raise ValueError(
                        "The expected document ID and filename refer to different documents."
                    )
            if (
                case.expected_page is not None
                and matching_documents
                and not any(
                    int(document.get("page_count") or 0) >= case.expected_page
                    for document in matching_documents
                )
            ):
                raise ValueError(
                    f"Expected page {case.expected_page} is outside the indexed document range."
                )

    def _retrieve(self, query: str, strategy: str, top_k: int) -> list[RetrievedChunk]:
        if strategy == "dense":
            if self.retriever.embedder is None or self.retriever.vector_store is None:
                raise RuntimeError("Dense evaluation requires the embedding and vector services.")
            results = self.retriever.vector_store.query(
                self.retriever.embedder.embed_query(query),
                top_k=top_k,
            )
            return [
                RetrievedChunk(
                    chunk=item["chunk"],
                    dense_score=float(item["score"]),
                    final_rank=rank,
                )
                for rank, item in enumerate(results, start=1)
            ]
        if strategy == "bm25":
            bm25 = self.retriever.bm25_retriever
            if bm25 is None:
                raise RuntimeError("BM25 evaluation requires the lexical retrieval index.")
            results = bm25.search(query, top_k=top_k)
            return [
                RetrievedChunk(
                    chunk=item["chunk"],
                    bm25_score=float(item["score"]),
                    final_rank=rank,
                )
                for rank, item in enumerate(results, start=1)
            ]

        candidates = self.retriever.retrieve(
            query,
            top_n=max(top_k * 3, top_k),
        )
        if strategy == "hybrid":
            return candidates[:top_k]
        return self.reranker.rerank(query, candidates, top_k=top_k)

    @staticmethod
    def _is_relevant(case: EvalCase, chunk: TextChunk) -> bool:
        if case.expected_doc_id and chunk.doc_id != case.expected_doc_id:
            return False
        if case.expected_filename and (
            chunk.filename.casefold() != case.expected_filename.casefold()
        ):
            return False
        if case.expected_page is not None and case.expected_page not in chunk.page_numbers:
            return False
        if case.expected_keywords:
            content = chunk.text.casefold()
            if not all(keyword.casefold() in content for keyword in case.expected_keywords):
                return False
        return True

    @staticmethod
    def _aggregate(strategy: str, case_results: list[EvalCaseResult]) -> EvalMetrics:
        rows = [result for result in case_results if result.strategy == strategy]
        count = len(rows)
        return EvalMetrics(
            strategy=strategy,
            recall_at_k=sum(row.recall_at_k for row in rows) / count,
            precision_at_k=sum(row.precision_at_k for row in rows) / count,
            mrr=sum(row.reciprocal_rank for row in rows) / count,
            ndcg_at_k=sum(row.ndcg_at_k for row in rows) / count,
            avg_latency_ms=sum(row.latency_ms for row in rows) / count,
            case_count=count,
        )
