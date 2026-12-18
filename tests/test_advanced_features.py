from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.evaluation.evaluator import EvalCase, RAGEvaluator
from backend.generation.document_summarizer import DocumentSummarizer
from backend.generation.llm_generator import (
    INSUFFICIENT_EVIDENCE,
    Citation,
    GenerationResult,
    LLMGenerator,
)
from backend.ingestion.chunker import TextChunk
from backend.rag_pipeline import RAGPipeline
from backend.retrieval.bm25_retriever import BM25Retriever
from backend.retrieval.hybrid_retriever import RetrievedChunk
from config import Settings
from database.sqlite_manager import SQLiteManager
from frontend.state import load_workspace_snapshot


def _insert_indexed_document(
    database: SQLiteManager,
    *,
    doc_id: str,
    filename: str,
    page_number: int,
    text: str,
) -> TextChunk:
    database.start_document(
        doc_id=doc_id,
        filename=filename,
        file_path=f"C:/documents/{filename}",
        sha256_hash=f"hash-{doc_id}",
        file_size_bytes=len(text),
    )
    chunk = TextChunk(
        chunk_id=f"chunk-{doc_id}",
        doc_id=doc_id,
        filename=filename,
        chunk_index=0,
        page_start=page_number,
        page_end=page_number,
        page_numbers=[page_number],
        token_count=len(text.split()),
        char_count=len(text),
        text=text,
    )
    database.mark_document_indexed(
        doc_id,
        [chunk],
        page_count=page_number,
        metadata={"title": filename},
    )
    return chunk


def test_document_summarizer_uses_persisted_chunks_and_hierarchical_reduction(
    tmp_path: Path,
) -> None:
    database = SQLiteManager(tmp_path / "summary.db")
    database.initialize()
    _insert_indexed_document(
        database,
        doc_id="summary-doc",
        filename="summary.pdf",
        page_number=1,
        text="The first section explains the system architecture.",
    )
    _insert_indexed_document(
        database,
        doc_id="summary-doc-2",
        filename="other.pdf",
        page_number=2,
        text="This is a distinct document.",
    )
    # Keep both chunks under one document to exercise the map and reduce passes.
    second_chunk = TextChunk(
        chunk_id="summary-chunk-2",
        doc_id="summary-doc",
        filename="summary.pdf",
        chunk_index=1,
        page_start=3,
        page_end=3,
        page_numbers=[3],
        token_count=8,
        char_count=51,
        text="The conclusion describes deployment and constraints.",
    )
    database.mark_document_indexed(
        "summary-doc",
        [database.get_chunks(["summary-doc"])[0], second_chunk],
        page_count=3,
        metadata={"title": "summary.pdf"},
    )

    class FakeSummaryGenerator:
        model = "test-ollama"

        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def summarize_source_text(self, text: str, *, purpose: str) -> str:
            self.calls.append((text, purpose))
            return f"Grounded summary {len(self.calls)}."

    generator = FakeSummaryGenerator()
    summary = DocumentSummarizer(
        database=database,
        generator=generator,  # type: ignore[arg-type]
        chunks_per_pass=1,
    ).summarize("summary-doc")

    assert summary.filename == "summary.pdf"
    assert summary.chunk_count == 2
    assert summary.source_pages == [1, 3]
    assert summary.model_name == "test-ollama"
    assert "architecture" in generator.calls[0][0]
    assert "deployment" in generator.calls[1][0]
    assert "Synthesize" in generator.calls[2][1]
    assert summary.summary == "Grounded summary 3."


def test_document_summarizer_rejects_missing_or_unindexed_documents(
    tmp_path: Path,
) -> None:
    database = SQLiteManager(tmp_path / "summary.db")
    database.initialize()

    class NeverCalledGenerator:
        model = "test"

        def summarize_source_text(self, text: str, *, purpose: str) -> str:
            raise AssertionError("No summary request should be sent.")

    summarizer = DocumentSummarizer(
        database=database,
        generator=NeverCalledGenerator(),  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="missing or is not indexed"):
        summarizer.summarize("missing")
    database.start_document(
        doc_id="empty-doc",
        filename="empty.pdf",
        file_path="C:/documents/empty.pdf",
        sha256_hash="hash-empty-doc",
        file_size_bytes=100,
    )
    database.mark_document_indexed("empty-doc", [], page_count=1, metadata={})
    with pytest.raises(ValueError, match="no searchable text chunks"):
        summarizer.summarize("empty-doc")


def test_llm_summary_generation_uses_the_supplied_document_excerpt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_post(url: str, *, json: dict[str, Any], timeout: int) -> httpx.Response:
        assert "The actual source content is included." in json["messages"][1]["content"]
        assert "only information" in json["messages"][0]["content"]
        return httpx.Response(
            200,
            json={"message": {"content": "Summary of the actual source."}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("backend.generation.llm_generator.httpx.post", fake_post)
    summary = LLMGenerator().summarize_source_text(
        "[real.pdf; page 3] The actual source content is included.",
        purpose="Summarize key claims.",
    )

    assert summary == "Summary of the actual source."


def test_normal_llm_generation_sends_question_without_retrieval_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_post(url: str, *, json: dict[str, Any], timeout: int) -> httpx.Response:
        messages = json["messages"]
        assert messages[1]["content"] == "Explain hybrid retrieval."
        assert "Retrieved" not in messages[1]["content"]
        assert "helpful assistant" in messages[0]["content"]
        return httpx.Response(
            200,
            json={"message": {"content": "An ungrounded baseline answer."}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("backend.generation.llm_generator.httpx.post", fake_post)
    result = LLMGenerator().generate_ungrounded_answer("Explain hybrid retrieval.")

    assert result.answer == "An ungrounded baseline answer."
    assert not result.evidence_found
    assert result.citations == []


def test_document_comparison_retrieves_independently_from_both_documents(
    tmp_path: Path,
) -> None:
    database = SQLiteManager(tmp_path / "compare.db")
    database.initialize()
    chunk_a = _insert_indexed_document(
        database,
        doc_id="doc-a",
        filename="a.pdf",
        page_number=2,
        text="Document A describes an event-driven architecture.",
    )
    chunk_b = _insert_indexed_document(
        database,
        doc_id="doc-b",
        filename="b.pdf",
        page_number=5,
        text="Document B describes a batch-processing architecture.",
    )

    class ScopedRetriever:
        def __init__(self) -> None:
            self.bm25_retriever = BM25Retriever()
            self.queries: list[list[str] | None] = []

        def retrieve(
            self,
            query: str,
            *,
            top_n: int,
            doc_ids: list[str] | None,
        ) -> list[RetrievedChunk]:
            self.queries.append(doc_ids)
            chunk = chunk_a if doc_ids == ["doc-a"] else chunk_b
            return [RetrievedChunk(chunk=chunk)]

    class FakeReranker:
        def rerank(
            self,
            query: str,
            candidates: list[RetrievedChunk],
            *,
            top_k: int,
        ) -> list[RetrievedChunk]:
            return [item.model_copy(update={"rerank_score": 1.0}) for item in candidates]

    class FakeGenerator:
        model = "test-ollama"

        def __init__(self) -> None:
            self.evidence: list[RetrievedChunk] = []

        def generate_grounded_answer(
            self,
            query: str,
            evidence: list[RetrievedChunk],
        ) -> GenerationResult:
            self.evidence = evidence
            citations = [
                Citation(
                    citation_id=f"S{index}",
                    doc_id=item.chunk.doc_id,
                    filename=item.chunk.filename,
                    page_start=item.chunk.page_start,
                    page_end=item.chunk.page_end,
                    chunk_id=item.chunk.chunk_id,
                    snippet=item.chunk.text,
                    rerank_score=item.rerank_score,
                )
                for index, item in enumerate(evidence, start=1)
            ]
            return GenerationResult(
                answer="The documents describe different processing approaches [S1] [S2].",
                evidence_found=True,
                citations=citations,
                model_name=self.model,
            )

    retriever = ScopedRetriever()
    generator = FakeGenerator()
    result = RAGPipeline(
        retriever=retriever,  # type: ignore[arg-type]
        reranker=FakeReranker(),  # type: ignore[arg-type]
        generator=generator,  # type: ignore[arg-type]
        database=database,
    ).compare_documents("doc-a", "doc-b", focus="architecture")

    assert retriever.queries == [["doc-a"], ["doc-b"]]
    assert {item.chunk.doc_id for item in generator.evidence} == {"doc-a", "doc-b"}
    assert {citation.filename for citation in result.citations} == {"a.pdf", "b.pdf"}
    assert result.evidence_found


def test_document_comparison_rejects_missing_and_duplicate_selection(
    tmp_path: Path,
) -> None:
    database = SQLiteManager(tmp_path / "compare.db")
    database.initialize()
    _insert_indexed_document(
        database,
        doc_id="doc-a",
        filename="a.pdf",
        page_number=1,
        text="Document A evidence.",
    )

    class UnusedService:
        bm25_retriever = BM25Retriever()

        def retrieve(self, *args: Any, **kwargs: Any) -> list[RetrievedChunk]:
            raise AssertionError("Retrieval should not run for invalid document IDs.")

    pipeline = RAGPipeline(
        retriever=UnusedService(),  # type: ignore[arg-type]
        reranker=object(),  # type: ignore[arg-type]
        generator=object(),  # type: ignore[arg-type]
        database=database,
    )
    with pytest.raises(ValueError, match="different documents"):
        pipeline.compare_documents("doc-a", "doc-a")
    with pytest.raises(ValueError, match="must still be indexed"):
        pipeline.compare_documents("doc-a", "missing")


def test_document_comparison_refuses_one_sided_evidence(tmp_path: Path) -> None:
    database = SQLiteManager(tmp_path / "compare.db")
    database.initialize()
    chunk_a = _insert_indexed_document(
        database,
        doc_id="doc-a",
        filename="a.pdf",
        page_number=1,
        text="Only document A has matching evidence.",
    )
    _insert_indexed_document(
        database,
        doc_id="doc-b",
        filename="b.pdf",
        page_number=1,
        text="Document B has unrelated text.",
    )

    class OneSidedRetriever:
        bm25_retriever = BM25Retriever()

        def retrieve(
            self,
            query: str,
            *,
            top_n: int,
            doc_ids: list[str] | None,
        ) -> list[RetrievedChunk]:
            return [RetrievedChunk(chunk=chunk_a)] if doc_ids == ["doc-a"] else []

    class FakeReranker:
        def rerank(
            self,
            query: str,
            candidates: list[RetrievedChunk],
            *,
            top_k: int,
        ) -> list[RetrievedChunk]:
            return [item.model_copy(update={"rerank_score": 1.0}) for item in candidates]

    class NeverCalledGenerator:
        model = "test"

        def generate_grounded_answer(self, *args: Any, **kwargs: Any) -> GenerationResult:
            raise AssertionError("A one-sided comparison must not be generated.")

    result = RAGPipeline(
        retriever=OneSidedRetriever(),  # type: ignore[arg-type]
        reranker=FakeReranker(),  # type: ignore[arg-type]
        generator=NeverCalledGenerator(),  # type: ignore[arg-type]
        database=database,
    ).compare_documents("doc-a", "doc-b")

    assert result.answer == INSUFFICIENT_EVIDENCE
    assert not result.evidence_found
    assert result.citations == []


def test_retrieval_evaluator_calculates_metrics_and_persists_case_results(
    tmp_path: Path,
) -> None:
    database = SQLiteManager(tmp_path / "evaluation.db")
    database.initialize()
    chunk_a = _insert_indexed_document(
        database,
        doc_id="eval-a",
        filename="a.pdf",
        page_number=1,
        text="Background material about unrelated operations.",
    )
    chunk_b = _insert_indexed_document(
        database,
        doc_id="eval-b",
        filename="b.pdf",
        page_number=2,
        text="UniqueKeyword describes the supported retrieval method.",
    )
    second_relevant_chunk = TextChunk(
        chunk_id="chunk-eval-b-2",
        doc_id="eval-b",
        filename="b.pdf",
        chunk_index=1,
        page_start=2,
        page_end=2,
        page_numbers=[2],
        token_count=6,
        char_count=43,
        text="UniqueKeyword provides a second relevant passage.",
    )
    database.mark_document_indexed(
        "eval-b",
        [chunk_b, second_relevant_chunk],
        page_count=2,
        metadata={"title": "b.pdf"},
    )

    class FakeEmbedder:
        def embed_query(self, query: str) -> list[float]:
            return [1.0, 0.0]

    class FakeVectorStore:
        def query(
            self,
            embedding: list[float],
            *,
            top_k: int,
            doc_ids: list[str] | None = None,
        ) -> list[dict[str, Any]]:
            return [
                {"chunk": chunk_b, "score": 0.9},
                {"chunk": chunk_a, "score": 0.5},
            ][:top_k]

    class FakeRetriever:
        def __init__(self) -> None:
            self.embedder = FakeEmbedder()
            self.vector_store = FakeVectorStore()
            self.bm25_retriever = BM25Retriever()
            self.bm25_retriever.rebuild(database.get_chunks())

        def retrieve(
            self,
            query: str,
            *,
            top_n: int,
            doc_ids: list[str] | None = None,
        ) -> list[RetrievedChunk]:
            return [
                RetrievedChunk(chunk=chunk_a),
                RetrievedChunk(chunk=chunk_b),
            ][:top_n]

    class FakeReranker:
        def rerank(
            self,
            query: str,
            candidates: list[RetrievedChunk],
            *,
            top_k: int,
        ) -> list[RetrievedChunk]:
            ordered = sorted(
                candidates,
                key=lambda item: item.chunk.doc_id != "eval-b",
            )[:top_k]
            return [
                item.model_copy(update={"rerank_score": 0.9, "final_rank": index})
                for index, item in enumerate(ordered, start=1)
            ]

    report = RAGEvaluator(
        retriever=FakeRetriever(),  # type: ignore[arg-type]
        reranker=FakeReranker(),  # type: ignore[arg-type]
        database=database,
    ).evaluate(
        [
            EvalCase(
                question="What is UniqueKeyword?",
                expected_doc_id="eval-b",
                expected_filename="b.pdf",
                expected_page=2,
                expected_keywords=["UniqueKeyword"],
            )
        ],
        dataset_name="unit-ground-truth.json",
        top_k=2,
    )

    metrics = {metric.strategy: metric for metric in report.summary_metrics}
    assert metrics["dense"].recall_at_k == 0.5
    assert metrics["dense"].precision_at_k == 0.5
    assert metrics["bm25"].recall_at_k == 1
    assert metrics["bm25"].precision_at_k == 1
    assert metrics["hybrid"].mrr == 0.5
    assert metrics["hybrid"].recall_at_k == 0.5
    assert metrics["hybrid_rerank"].mrr == 1
    assert metrics["hybrid_rerank"].recall_at_k == 0.5
    assert metrics["hybrid_rerank"].citation_accuracy is None
    assert len(report.case_results) == 4

    database.save_evaluation_run(
        run_id=report.run_id,
        dataset_name=report.dataset_name,
        strategies=report.strategies,
        top_k=report.top_k,
        summary_metrics={
            metric.strategy: metric.model_dump(exclude={"strategy"})
            for metric in report.summary_metrics
        },
        case_results=[result.model_dump() for result in report.case_results],
    )
    with sqlite3.connect(database.db_path) as connection:
        run_count = connection.execute(
            "SELECT COUNT(*) FROM eval_runs WHERE run_id = ?",
            (report.run_id,),
        ).fetchone()[0]
        result_count = connection.execute(
            "SELECT COUNT(*) FROM eval_results WHERE run_id = ?",
            (report.run_id,),
        ).fetchone()[0]
        saved = json.loads(
            connection.execute(
                "SELECT summary_metrics_json FROM eval_runs WHERE run_id = ?",
                (report.run_id,),
            ).fetchone()[0]
        )
    assert run_count == 1
    assert result_count == 4
    assert saved["hybrid_rerank"]["mrr"] == 1
    snapshot = load_workspace_snapshot(
        Settings(
            documents_dir=str(tmp_path / "documents"),
            assets_dir=str(tmp_path / "assets"),
            database_dir=str(tmp_path),
            chroma_db_dir=str(tmp_path / "chroma"),
            sqlite_db_path=str(database.db_path),
        )
    )
    assert snapshot.eval_runs[0]["run_id"] == report.run_id
    assert len(snapshot.eval_runs[0]["case_results"]) == 4


def test_evaluator_rejects_missing_ground_truth_documents(tmp_path: Path) -> None:
    database = SQLiteManager(tmp_path / "evaluation.db")
    database.initialize()

    class UnusedRetriever:
        embedder = None
        vector_store = None
        bm25_retriever = BM25Retriever()

    evaluator = RAGEvaluator(
        retriever=UnusedRetriever(),  # type: ignore[arg-type]
        reranker=object(),  # type: ignore[arg-type]
        database=database,
    )
    with pytest.raises(ValueError, match="is not indexed"):
        evaluator.evaluate(
            [EvalCase(question="Where?", expected_filename="missing.pdf")],
            dataset_name="missing-source",
            strategies=["bm25"],
        )


def test_rag_pipeline_persists_real_chat_and_retrieval_telemetry(
    tmp_path: Path,
) -> None:
    database = SQLiteManager(tmp_path / "telemetry.db")
    database.initialize()
    chunk = _insert_indexed_document(
        database,
        doc_id="telemetry-doc",
        filename="telemetry.pdf",
        page_number=4,
        text="This indexed excerpt is used as grounded evidence.",
    )

    class FakeRetriever:
        def __init__(self) -> None:
            self.bm25_retriever = BM25Retriever()

        def retrieve(
            self,
            query: str,
            *,
            top_n: int,
            doc_ids: list[str] | None,
        ) -> list[RetrievedChunk]:
            return [RetrievedChunk(chunk=chunk)]

    class FakeReranker:
        def rerank(
            self,
            query: str,
            candidates: list[RetrievedChunk],
            *,
            top_k: int,
        ) -> list[RetrievedChunk]:
            return [item.model_copy(update={"rerank_score": 1.2}) for item in candidates]

    class FakeGenerator:
        def generate_grounded_answer(
            self,
            query: str,
            evidence: list[RetrievedChunk],
        ) -> GenerationResult:
            return GenerationResult(
                answer="The indexed excerpt supplies evidence [S1].",
                evidence_found=True,
                citations=[
                    Citation(
                        citation_id="S1",
                        doc_id=chunk.doc_id,
                        filename=chunk.filename,
                        page_start=chunk.page_start,
                        page_end=chunk.page_end,
                        chunk_id=chunk.chunk_id,
                        snippet=chunk.text,
                        rerank_score=1.2,
                    )
                ],
                latency_ms=7.5,
                model_name="test-model",
            )

    answer = RAGPipeline(
        retriever=FakeRetriever(),  # type: ignore[arg-type]
        reranker=FakeReranker(),  # type: ignore[arg-type]
        generator=FakeGenerator(),  # type: ignore[arg-type]
        database=database,
    ).answer("What evidence is indexed?", session_id="real-session")
    snapshot = load_workspace_snapshot(
        Settings(
            documents_dir=str(tmp_path / "documents"),
            assets_dir=str(tmp_path / "assets"),
            database_dir=str(tmp_path),
            chroma_db_dir=str(tmp_path / "chroma"),
            sqlite_db_path=str(database.db_path),
        )
    )

    assert answer.evidence_found
    assert snapshot.total_rag_queries == 1
    assert snapshot.grounded_queries == 1
    assert snapshot.recent_latencies[0]["llm_ms"] == 7.5
    assert snapshot.citation_hotspots[0]["filename"] == "telemetry.pdf"
    with sqlite3.connect(database.db_path) as connection:
        stored_messages = connection.execute(
            "SELECT role, content FROM chat_messages WHERE session_id = ? ORDER BY role",
            ("real-session",),
        ).fetchall()
    assert {row[0] for row in stored_messages} == {"assistant", "user"}
