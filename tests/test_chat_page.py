from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

import frontend.pages.ai_knowledge_chat as chat_page
from backend.generation.llm_generator import INSUFFICIENT_EVIDENCE, Citation, GenerationResult
from frontend.state import ModuleReadiness, WorkspaceSnapshot


class RecordingPipeline:
    def __init__(self, result: GenerationResult | None = None, error: Exception | None = None):
        self.result = result or GenerationResult(
            answer="The document records page-aware citations [S1].",
            evidence_found=True,
            citations=[
                Citation(
                    citation_id="S1",
                    doc_id="doc-1",
                    filename="guide.pdf",
                    page_start=7,
                    page_end=7,
                    chunk_id="chunk-1",
                    snippet="Citations preserve their source page numbers.",
                    rerank_score=1.8,
                )
            ],
            followup_questions=["Which page contains the citation details?"],
            model_name="llama3.2:3b",
            latency_ms=125.0,
            retrieval_debug={
                "query": "How are citations recorded?",
                "selected_document_ids": None,
                "dense_result_count": 1,
                "bm25_result_count": 1,
                "hybrid_result_count": 1,
                "reranked_result_count": 1,
                "evidence_threshold": -2.5,
                "evidence_validation_passed_count": 1,
                "evidence_validation_result": True,
                "generation_evidence_found": True,
                "results": [
                    {
                        "chunk_id": "chunk-1",
                        "doc_id": "doc-1",
                        "filename": "guide.pdf",
                        "page_start": 7,
                        "page_end": 7,
                        "page_numbers": [7],
                        "dense_score": 0.8,
                        "dense_rank": 1,
                        "bm25_score": 2.4,
                        "bm25_rank": 1,
                        "rrf_score": 0.016,
                        "rerank_score": 1.8,
                        "passes_evidence_validation": True,
                        "text": "Citations preserve their source page numbers.",
                    }
                ],
            },
        )
        self.error = error
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def answer(self, query: str, **kwargs: Any) -> GenerationResult:
        self.calls.append((query, kwargs))
        if self.error:
            raise self.error
        return self.result


def _configure_chat_page(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pipeline: RecordingPipeline,
) -> None:
    source_pdf = tmp_path / "guide.pdf"
    source_pdf.write_bytes(b"%PDF-1.4 test fixture")
    snapshot = WorkspaceSnapshot(
        db_initialized=True,
        documents=[
            {
                "doc_id": "doc-1",
                "filename": "guide.pdf",
                "file_path": str(source_pdf),
                "status": "indexed",
            }
        ],
        readiness=ModuleReadiness(
            database_ready=True,
            ingestion_ready=True,
            embeddings_ready=True,
            retrieval_ready=True,
            generation_ready=True,
            evaluation_ready=True,
        ),
    )
    monkeypatch.setattr(chat_page, "get_settings", lambda: object())
    monkeypatch.setattr(
        chat_page,
        "get_model_preferences",
        lambda settings: {"top_k": 4, "ollama_model": "llama3.2:3b"},
    )
    monkeypatch.setattr(chat_page, "load_workspace_snapshot", lambda settings: snapshot)
    monkeypatch.setattr(
        chat_page,
        "get_rag_pipeline",
        lambda settings, preferences: pipeline,
    )


def _run_page() -> AppTest:
    return AppTest.from_string(
        "from frontend.pages.ai_knowledge_chat import render_page; render_page()",
        default_timeout=30,
    ).run()


def test_chat_page_submits_to_rag_shows_evidence_and_runs_followup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pipeline = RecordingPipeline()
    _configure_chat_page(monkeypatch, tmp_path, pipeline)
    app = _run_page()
    assert not app.exception

    app.chat_input[0].set_value("How are citations recorded?").run()

    assert not app.exception
    assert pipeline.calls[0][0] == "How are citations recorded?"
    assert pipeline.calls[0][1] == {
        "doc_ids": None,
        "top_k": 4,
        "session_id": app.session_state["nx_chat_session_id"],
        "include_retrieval_debug": True,
    }
    assert any(
        "The document records page-aware citations [S1]." in item.value for item in app.markdown
    )
    assert any(item.label == "Retrieval Debug (temporary)" for item in app.expander)
    assert any(item.label == "guide.pdf · p. 7" for item in app.expander)
    assert any(item.label == "Open or download original PDF" for item in app.get("download_button"))

    followup = next(
        button
        for button in app.button
        if button.label == "Which page contains the citation details?"
    )
    followup.click().run()

    assert not app.exception
    assert [query for query, _ in pipeline.calls] == [
        "How are citations recorded?",
        "Which page contains the citation details?",
    ]


def test_chat_page_displays_no_evidence_without_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pipeline = RecordingPipeline(
        result=GenerationResult(
            answer=INSUFFICIENT_EVIDENCE,
            evidence_found=False,
            model_name="llama3.2:3b",
        )
    )
    _configure_chat_page(monkeypatch, tmp_path, pipeline)
    app = _run_page()

    app.chat_input[0].set_value("What does an unrelated source say?").run()

    assert not app.exception
    assert any(
        "No supporting evidence was found in the indexed documents." in warning.value
        for warning in app.warning
    )
    assert not app.expander
    assert not app.get("download_button")


def test_chat_page_surfaces_backend_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pipeline = RecordingPipeline(error=RuntimeError("Ollama is unavailable"))
    _configure_chat_page(monkeypatch, tmp_path, pipeline)
    app = _run_page()

    app.chat_input[0].set_value("How are citations recorded?").run()

    assert not app.exception
    assert any(
        "Unable to answer the previous question: Ollama is unavailable" in item.value
        for item in app.error
    )
