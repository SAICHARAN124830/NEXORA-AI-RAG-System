"""End-to-end retrieval, reranking, and grounded answer orchestration."""

from __future__ import annotations

import uuid
from time import perf_counter

from backend.generation.llm_generator import (
    INSUFFICIENT_EVIDENCE,
    GenerationResult,
    LLMGenerator,
)
from backend.retrieval.hybrid_retriever import HybridRetriever
from backend.retrieval.reranker import CrossEncoderReranker
from database.sqlite_manager import SQLiteManager


class RAGPipeline:
    """Run hybrid retrieval and evidence-gated grounded generation."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        generator: LLMGenerator,
        min_rerank_score: float = -2.5,
        database: SQLiteManager | None = None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.min_rerank_score = min_rerank_score
        self.database = database

    def answer(
        self,
        query: str,
        *,
        doc_ids: list[str] | None = None,
        top_k: int = 5,
        session_id: str | None = None,
        include_retrieval_debug: bool = False,
    ) -> GenerationResult:
        """Return a grounded answer or an explicit insufficient-evidence response."""
        if not query.strip():
            raise ValueError("Query text must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least one.")
        if self.database is not None:
            bm25 = self.retriever.bm25_retriever
            if bm25 is None:
                raise RuntimeError("The lexical retrieval index is not configured.")
            bm25.rebuild(self.database.get_chunks())

        retrieve_started = perf_counter()
        if include_retrieval_debug:
            candidates, retrieval_counts = self.retriever.retrieve_with_diagnostics(
                query,
                top_n=max(top_k, top_k * 3),
                doc_ids=doc_ids,
            )
        else:
            candidates = self.retriever.retrieve(
                query,
                top_n=max(top_k, top_k * 3),
                doc_ids=doc_ids,
            )
            retrieval_counts = {}
        retrieve_ms = round((perf_counter() - retrieve_started) * 1000, 1)
        rerank_started = perf_counter()
        reranked = self.reranker.rerank(query, candidates, top_k=top_k)
        rerank_ms = round((perf_counter() - rerank_started) * 1000, 1)
        supported = [
            item
            for item in reranked
            if item.rerank_score is not None and item.rerank_score >= self.min_rerank_score
        ]
        result = self.generator.generate_grounded_answer(query, supported)
        if include_retrieval_debug:
            supported_ids = {item.chunk.chunk_id for item in supported}
            result = result.model_copy(
                update={
                    "retrieval_debug": {
                        "query": query,
                        "selected_document_ids": doc_ids,
                        **retrieval_counts,
                        "reranked_result_count": len(reranked),
                        "evidence_threshold": self.min_rerank_score,
                        "evidence_validation_passed_count": len(supported),
                        "evidence_validation_result": bool(supported),
                        "generation_evidence_found": result.evidence_found,
                        "results": [
                            {
                                "chunk_id": item.chunk.chunk_id,
                                "doc_id": item.chunk.doc_id,
                                "filename": item.chunk.filename,
                                "page_start": item.chunk.page_start,
                                "page_end": item.chunk.page_end,
                                "page_numbers": item.chunk.page_numbers,
                                "dense_score": item.dense_score,
                                "dense_rank": item.dense_rank,
                                "bm25_score": item.bm25_score,
                                "bm25_rank": item.bm25_rank,
                                "rrf_score": item.rrf_score,
                                "rerank_score": item.rerank_score,
                                "passes_evidence_validation": item.chunk.chunk_id
                                in supported_ids,
                                "text": item.chunk.text,
                            }
                            for item in reranked
                        ],
                    }
                }
            )
        if self.database is not None:
            supported_ids = {item.chunk.chunk_id for item in supported}
            self.database.record_rag_interaction(
                session_id=session_id or str(uuid.uuid4()),
                question=query,
                answer=result.answer,
                evidence_found=result.evidence_found,
                embed_ms=0.0,
                retrieve_ms=retrieve_ms,
                rerank_ms=rerank_ms,
                llm_ms=result.latency_ms,
                retrieval_traces=[
                    {
                        "chunk_id": item.chunk.chunk_id,
                        "doc_id": item.chunk.doc_id,
                        "filename": item.chunk.filename,
                        "page_start": item.chunk.page_start,
                        "dense_score": item.dense_score,
                        "bm25_score": item.bm25_score,
                        "rerank_score": item.rerank_score,
                        "used_in_context": item.chunk.chunk_id in supported_ids,
                    }
                    for item in reranked
                ],
            )
        return result

    def compare_documents(
        self,
        doc_id_a: str,
        doc_id_b: str,
        *,
        focus: str = "",
        top_k_per_document: int = 3,
    ) -> GenerationResult:
        """Compare two indexed documents using separately retrieved evidence."""
        if not doc_id_a or not doc_id_b:
            raise ValueError("Select two indexed documents to compare.")
        if doc_id_a == doc_id_b:
            raise ValueError("Choose two different documents for comparison.")
        if top_k_per_document < 1:
            raise ValueError("top_k_per_document must be at least one.")
        if self.database is None:
            raise RuntimeError("Document comparison requires the persistent document database.")

        documents = [
            self.database.get_document_by_id(doc_id_a),
            self.database.get_document_by_id(doc_id_b),
        ]
        if any(document is None or document.get("status") != "indexed" for document in documents):
            raise ValueError("Both selected documents must still be indexed in the library.")
        document_a, document_b = documents
        if document_a is None or document_b is None:
            raise ValueError("One or both selected documents are no longer in the library.")

        bm25 = self.retriever.bm25_retriever
        if bm25 is None:
            raise RuntimeError("The lexical retrieval index is not configured.")
        bm25.rebuild(self.database.get_chunks())

        focus_text = focus.strip() or "key topics, claims, conclusions, and supporting details"
        query = f"Compare the document's {focus_text}."
        evidence = []
        for doc_id in (doc_id_a, doc_id_b):
            candidates = self.retriever.retrieve(
                query,
                top_n=top_k_per_document * 3,
                doc_ids=[doc_id],
            )
            reranked = self.reranker.rerank(
                query,
                candidates,
                top_k=top_k_per_document,
            )
            evidence.extend(
                item
                for item in reranked
                if item.rerank_score is not None and item.rerank_score >= self.min_rerank_score
            )

        if {item.chunk.doc_id for item in evidence} != {doc_id_a, doc_id_b}:
            return GenerationResult(
                answer=INSUFFICIENT_EVIDENCE,
                evidence_found=False,
                model_name=self.generator.model,
            )
        comparison_query = (
            f"Compare {document_a['filename']} and {document_b['filename']} on {focus_text}. "
            "Identify supported similarities and differences; state when the evidence does not "
            "establish a comparison. Cite each factual claim using the supplied source IDs."
        )
        return self.generator.generate_grounded_answer(comparison_query, evidence)
