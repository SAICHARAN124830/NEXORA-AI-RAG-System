from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

import frontend.pages.document_comparison as comparison_page
import frontend.pages.document_summarization as summary_page
import frontend.pages.knowledge_analytics as analytics_page
import frontend.pages.rag_evaluation_lab as evaluation_page
from backend.evaluation.evaluator import EvalCase, EvalCaseResult, EvalMetrics, EvaluationReport
from backend.generation.document_summarizer import DocumentSummary
from backend.generation.llm_generator import Citation, GenerationResult
from frontend.state import WorkspaceSnapshot


def _app(module: str, function: str = "render_page") -> AppTest:
    return AppTest.from_string(
        f"from {module} import {function}; {function}()",
        default_timeout=30,
    ).run()


def _snapshot(tmp_path: Path, *, count: int = 2) -> WorkspaceSnapshot:
    docs = []
    for index in range(count):
        doc_id = f"doc-{index + 1}"
        path = tmp_path / f"document-{index + 1}.pdf"
        path.write_bytes(b"%PDF-1.4 test source file")
        docs.append(
            {
                "doc_id": doc_id,
                "filename": f"document-{index + 1}.pdf",
                "file_path": str(path),
                "status": "indexed",
                "page_count": index + 4,
                "chunk_count": index + 2,
                "total_tokens": (index + 2) * 500,
            }
        )
    return WorkspaceSnapshot(
        db_initialized=True,
        documents=docs,
        total_documents=count,
        indexed_documents=count,
    )


def test_document_summary_page_uses_real_service_and_shows_coverage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot = _snapshot(tmp_path, count=1)
    summary = DocumentSummary(
        doc_id="doc-1",
        filename="document-1.pdf",
        summary="The source describes its verified architecture and operating constraints.",
        chunk_count=4,
        source_pages=[1, 2, 4],
        model_name="llama3.2:3b",
        latency_ms=142.0,
    )

    class FakeSummarizer:
        def summarize(self, doc_id: str) -> DocumentSummary:
            assert doc_id == "doc-1"
            return summary

    monkeypatch.setattr(summary_page, "get_settings", lambda: object())
    monkeypatch.setattr(summary_page, "get_model_preferences", lambda settings: {})
    monkeypatch.setattr(summary_page, "load_workspace_snapshot", lambda settings: snapshot)
    monkeypatch.setattr(summary_page, "get_document_summarizer", lambda *args: FakeSummarizer())

    app = _app("frontend.pages.document_summarization")
    app.button[0].click().run()

    assert not app.exception
    assert any("verified architecture" in element.value for element in app.markdown)
    assert any("Indexed source pages: 1, 2, 4" in element.value for element in app.caption)


def test_document_comparison_page_displays_balanced_real_citations(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot = _snapshot(tmp_path, count=2)
    result = GenerationResult(
        answer="The PDFs describe different deployment approaches [S1] [S2].",
        evidence_found=True,
        citations=[
            Citation(
                citation_id="S1",
                doc_id="doc-1",
                filename="document-1.pdf",
                page_start=2,
                page_end=2,
                chunk_id="chunk-1",
                snippet="Document one describes event-driven deployment.",
                rerank_score=1.4,
            ),
            Citation(
                citation_id="S2",
                doc_id="doc-2",
                filename="document-2.pdf",
                page_start=5,
                page_end=5,
                chunk_id="chunk-2",
                snippet="Document two describes scheduled batch processing.",
                rerank_score=1.1,
            ),
        ],
        model_name="llama3.2:3b",
        latency_ms=80.0,
    )

    class FakePipeline:
        def __init__(self) -> None:
            self.called: tuple[str, str, str, int] | None = None

        def compare_documents(
            self,
            doc_id_a: str,
            doc_id_b: str,
            *,
            focus: str,
            top_k_per_document: int,
        ) -> GenerationResult:
            self.called = (doc_id_a, doc_id_b, focus, top_k_per_document)
            return result

    pipeline = FakePipeline()
    monkeypatch.setattr(comparison_page, "get_settings", lambda: object())
    monkeypatch.setattr(comparison_page, "get_model_preferences", lambda settings: {})
    monkeypatch.setattr(comparison_page, "load_workspace_snapshot", lambda settings: snapshot)
    monkeypatch.setattr(
        comparison_page,
        "get_rag_pipeline",
        lambda *args: pipeline,
    )

    app = _app("frontend.pages.document_comparison")
    app.button[0].click().run()

    assert not app.exception
    assert pipeline.called == ("doc-1", "doc-2", "", 3)
    assert any("different deployment approaches" in element.value for element in app.markdown)
    assert {item.label for item in app.expander} == {
        "document-1.pdf · p. 2",
        "document-2.pdf · p. 5",
    }
    assert len(app.get("download_button")) == 2


def test_rag_vs_normal_llm_page_runs_and_persists_both_real_responses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot = _snapshot(tmp_path, count=1)
    rag_result = GenerationResult(
        answer="The source confirms the verified policy [S1].",
        evidence_found=True,
        citations=[
            Citation(
                citation_id="S1",
                doc_id="doc-1",
                filename="document-1.pdf",
                page_start=1,
                page_end=1,
                chunk_id="chunk-1",
                snippet="The verified policy is described here.",
                rerank_score=1.2,
            )
        ],
        model_name="llama3.2:3b",
        latency_ms=100.0,
    )
    normal_result = GenerationResult(
        answer="An ungrounded response from the baseline model.",
        evidence_found=False,
        model_name="llama3.2:3b",
        latency_ms=75.0,
    )

    class FakeDatabase:
        def __init__(self) -> None:
            self.saved: dict[str, Any] | None = None

        def save_evaluation_run(self, **kwargs: Any) -> None:
            self.saved = kwargs

    class FakeGenerator:
        def generate_ungrounded_answer(self, question: str) -> GenerationResult:
            assert question == "What does the policy say?"
            return normal_result

    class FakePipeline:
        def __init__(self) -> None:
            self.database = FakeDatabase()
            self.generator = FakeGenerator()
            self.question: str | None = None

        def answer(self, question: str) -> GenerationResult:
            self.question = question
            return rag_result

    pipeline = FakePipeline()
    monkeypatch.setattr(evaluation_page, "get_settings", lambda: object())
    monkeypatch.setattr(
        evaluation_page,
        "get_model_preferences",
        lambda settings: {"top_k": 3},
    )
    monkeypatch.setattr(evaluation_page, "load_workspace_snapshot", lambda settings: snapshot)
    monkeypatch.setattr(evaluation_page, "get_rag_pipeline", lambda *args: pipeline)

    app = _app("frontend.pages.rag_evaluation_lab")
    app.text_input[0].set_value("What does the policy say?")
    next(
        button
        for button in app.form_submit_button
        if button.label == "Run RAG vs Normal LLM Comparison"
    ).click().run()

    assert not app.exception
    assert pipeline.question == "What does the policy say?"
    assert pipeline.database.saved is not None
    assert pipeline.database.saved["strategies"] == ["rag", "normal_llm"]
    assert len(pipeline.database.saved["case_results"]) == 2
    assert any("ungrounded response from the baseline" in item.value for item in app.markdown)
    assert any("verified policy [S1]" in item.value for item in app.markdown)
    assert (
        sum(
            button.label == "Open or download original PDF" for button in app.get("download_button")
        )
        == 1
    )


def test_evaluation_page_runs_uploaded_ground_truth_and_saves_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    snapshot = _snapshot(tmp_path, count=1)
    report = EvaluationReport(
        run_id="run-1",
        dataset_name="cases.json",
        top_k=2,
        strategies=["hybrid"],
        summary_metrics=[
            EvalMetrics(
                strategy="hybrid",
                recall_at_k=1.0,
                precision_at_k=0.5,
                mrr=0.5,
                ndcg_at_k=0.63,
                avg_latency_ms=12.0,
                case_count=1,
            )
        ],
        case_results=[
            EvalCaseResult(
                question="Where is the source?",
                strategy="hybrid",
                relevant_chunk_count=1,
                recall_at_k=1.0,
                precision_at_k=0.5,
                reciprocal_rank=0.5,
                ndcg_at_k=0.63,
                latency_ms=12.0,
                retrieved=[
                    {
                        "chunk_id": "chunk-1",
                        "doc_id": "doc-1",
                        "filename": "document-1.pdf",
                        "page_start": 1,
                        "page_end": 1,
                        "relevant": True,
                    }
                ],
            )
        ],
    )

    class FakeDatabase:
        def __init__(self) -> None:
            self.saved: dict[str, Any] | None = None

        def save_evaluation_run(self, **kwargs: Any) -> None:
            self.saved = kwargs

    class FakePipeline:
        def __init__(self) -> None:
            self.database = FakeDatabase()
            self.retriever = object()
            self.reranker = object()

    class FakeEvaluator:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs["database"] is pipeline.database

        def evaluate(
            self,
            cases: list[Any],
            *,
            dataset_name: str,
            strategies: list[str],
            top_k: int,
        ) -> EvaluationReport:
            assert cases == [
                EvalCase(question="Where is the source?", expected_filename="document-1.pdf")
            ]
            assert dataset_name == "cases.json"
            assert strategies == ["hybrid"]
            assert top_k == 2
            return report

    pipeline = FakePipeline()
    monkeypatch.setattr(evaluation_page, "get_settings", lambda: object())
    monkeypatch.setattr(
        evaluation_page,
        "get_model_preferences",
        lambda settings: {"top_k": 3},
    )
    monkeypatch.setattr(evaluation_page, "load_workspace_snapshot", lambda settings: snapshot)
    monkeypatch.setattr(evaluation_page, "get_rag_pipeline", lambda *args: pipeline)
    monkeypatch.setattr(evaluation_page, "RAGEvaluator", FakeEvaluator)

    app = _app("frontend.pages.rag_evaluation_lab")
    app.file_uploader[0].set_value(
        (
            "cases.json",
            b'[{"question":"Where is the source?","expected_filename":"document-1.pdf"}]',
            "application/json",
        )
    ).run()
    strategy_widget = next(
        widget for widget in app.multiselect if widget.label == "Retrieval Strategies"
    )
    strategy_widget.set_value(["hybrid"]).run()
    next(widget for widget in app.slider if widget.label == "Evaluation Top-K").set_value(2).run()
    next(
        button for button in app.button if button.label == "Execute Evaluation Suite"
    ).click().run()

    assert not app.exception
    assert not app.error, [item.value for item in app.error]
    assert pipeline.database.saved is not None
    assert pipeline.database.saved["run_id"] == "run-1"
    assert len(pipeline.database.saved["case_results"]) == 1
    assert any("Latest Run Metrics" in item.value for item in app.markdown)


def test_knowledge_analytics_page_renders_persisted_metrics_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = WorkspaceSnapshot(
        db_initialized=True,
        documents=[
            {
                "doc_id": "doc-1",
                "filename": "real.pdf",
                "status": "indexed",
                "page_count": 3,
                "chunk_count": 2,
                "total_tokens": 750,
            }
        ],
        total_documents=1,
        indexed_documents=1,
        total_pages=3,
        total_chunks=2,
        total_tokens=750,
        chunk_tokens=[
            {
                "chunk_id": "chunk-1",
                "doc_id": "doc-1",
                "filename": "real.pdf",
                "page_start": 1,
                "page_end": 1,
                "token_count": 350,
                "char_count": 1500,
            }
        ],
        total_rag_queries=1,
        grounded_queries=1,
        avg_latency_ms=150.0,
        recent_latencies=[
            {
                "embed_ms": 10.0,
                "retrieve_ms": 30.0,
                "rerank_ms": 20.0,
                "llm_ms": 90.0,
            }
        ],
        citation_hotspots=[
            {"filename": "real.pdf", "page_start": 1, "hit_count": 1, "avg_rerank": 1.2}
        ],
    )
    monkeypatch.setattr(analytics_page, "get_settings", lambda: object())
    monkeypatch.setattr(analytics_page, "load_workspace_snapshot", lambda settings: snapshot)

    app = _app("frontend.pages.knowledge_analytics")

    assert not app.exception
    assert len(app.get("plotly_chart")) == 4
    assert any("150 ms" in item.value for item in app.html)


def test_eval_benchmark_parser_rejects_missing_ground_truth() -> None:
    with pytest.raises(ValueError, match="needs an expected document, page, or keyword"):
        evaluation_page._parse_eval_file(
            "bad.json",
            b'[{"question":"No labels"}]',
        )


def test_eval_benchmark_parser_accepts_json_and_csv_ground_truth() -> None:
    json_cases = evaluation_page._parse_eval_file(
        "benchmark.json",
        b'[{"question":"Where is the policy?","expected_filename":"policy.pdf","expected_page":4}]',
    )
    csv_cases = evaluation_page._parse_eval_file(
        "benchmark.csv",
        b'question,expected_doc_id,expected_keywords\nWhat is the control?,doc-7,"access,audit"\n',
    )

    assert json_cases[0].expected_filename == "policy.pdf"
    assert json_cases[0].expected_page == 4
    assert csv_cases[0].expected_doc_id == "doc-7"
    assert csv_cases[0].expected_keywords == ["access", "audit"]
