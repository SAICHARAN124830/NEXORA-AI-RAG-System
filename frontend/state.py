"""Frontend state management, real data adapters, and backend readiness checks.

Reads genuine corpus, telemetry, and evaluation records from SQLite when
present, probes local Ollama availability, and tracks session-scoped UI
preferences without fabricating placeholder documents or analytics.
"""

from __future__ import annotations

import ast
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

from config import PROJECT_ROOT, Settings, get_settings
from frontend.styles import AppearanceConfig


def _method_is_implemented(source_path: str, class_name: str, method_name: str) -> bool:
    """Check a backend method's source without importing its heavy runtime dependencies."""
    source = (PROJECT_ROOT / source_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=source_path)
    class_node = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name),
        None,
    )
    if class_node is None:
        return False
    method_node = next(
        (
            node
            for node in class_node.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == method_name
        ),
        None,
    )
    if method_node is None:
        return False
    return not any(
        isinstance(node, ast.Raise)
        and isinstance(node.exc, ast.Call)
        and isinstance(node.exc.func, ast.Name)
        and node.exc.func.id == "NotImplementedError"
        for node in ast.walk(method_node)
    )


@dataclass(frozen=True)
class ModuleReadiness:
    """Live implementation readiness of backend and database subsystems."""

    database_ready: bool
    ingestion_ready: bool
    embeddings_ready: bool
    retrieval_ready: bool
    generation_ready: bool
    evaluation_ready: bool

    @property
    def all_ready(self) -> bool:
        return (
            self.database_ready
            and self.ingestion_ready
            and self.embeddings_ready
            and self.retrieval_ready
            and self.generation_ready
            and self.evaluation_ready
        )


@dataclass(frozen=True)
class OllamaProbe:
    """Live reachability check for the local Ollama runtime."""

    reachable: bool
    model_available: bool
    configured_model: str
    available_models: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class WorkspaceSnapshot:
    """Real snapshot of documents, chunks, telemetry, and evaluation history."""

    db_initialized: bool
    documents: list[dict[str, Any]] = field(default_factory=list)
    total_documents: int = 0
    indexed_documents: int = 0
    total_pages: int = 0
    total_chunks: int = 0
    total_tokens: int = 0
    chunk_tokens: list[dict[str, Any]] = field(default_factory=list)
    total_rag_queries: int = 0
    grounded_queries: int = 0
    avg_latency_ms: float | None = None
    recent_latencies: list[dict[str, Any]] = field(default_factory=list)
    citation_hotspots: list[dict[str, Any]] = field(default_factory=list)
    eval_runs: list[dict[str, Any]] = field(default_factory=list)
    readiness: ModuleReadiness | None = None


def check_backend_readiness() -> ModuleReadiness:
    """Inspect whether backend and database methods have live implementations."""
    return ModuleReadiness(
        database_ready=_method_is_implemented(
            "database/sqlite_manager.py", "SQLiteManager", "initialize"
        ),
        ingestion_ready=(
            _method_is_implemented("backend/ingestion/pdf_extractor.py", "PDFExtractor", "extract")
            and _method_is_implemented(
                "backend/ingestion/chunker.py", "TokenChunker", "chunk_pages"
            )
        ),
        embeddings_ready=(
            _method_is_implemented("backend/embeddings/embedder.py", "Embedder", "embed_texts")
            and _method_is_implemented(
                "backend/retrieval/vector_store.py", "ChromaVectorStore", "add_chunks"
            )
        ),
        retrieval_ready=(
            _method_is_implemented("backend/retrieval/bm25_retriever.py", "BM25Retriever", "search")
            and _method_is_implemented(
                "backend/retrieval/hybrid_retriever.py", "HybridRetriever", "retrieve"
            )
            and _method_is_implemented(
                "backend/retrieval/reranker.py", "CrossEncoderReranker", "rerank"
            )
        ),
        generation_ready=_method_is_implemented(
            "backend/generation/llm_generator.py", "LLMGenerator", "generate_grounded_answer"
        ),
        evaluation_ready=_method_is_implemented(
            "backend/evaluation/evaluator.py", "RAGEvaluator", "evaluate"
        ),
    )


def probe_ollama_status(base_url: str, configured_model: str) -> OllamaProbe:
    """Probe Ollama /api/tags without blocking UI startup."""
    clean_url = base_url.rstrip("/")
    try:
        with httpx.Client(timeout=1.2) as client:
            resp = client.get(f"{clean_url}/api/tags")
            resp.raise_for_status()
            payload = resp.json()
    except Exception as exc:
        return OllamaProbe(
            reachable=False,
            model_available=False,
            configured_model=configured_model,
            error=f"Ollama not reachable at {clean_url} ({exc.__class__.__name__})",
        )

    models_raw = payload.get("models") or []
    names = [str(m.get("name", "")) for m in models_raw if m.get("name")]
    target = configured_model.strip().lower()
    available = any(
        n.lower() == target or n.lower() == f"{target}:latest" or n.lower().startswith(f"{target}-")
        for n in names
    )
    return OllamaProbe(
        reachable=True,
        model_available=available,
        configured_model=configured_model,
        available_models=names,
        error=None if available else f"Model '{configured_model}' is not pulled in Ollama.",
    )


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def load_workspace_snapshot(settings: Settings | None = None) -> WorkspaceSnapshot:
    """Load genuine corpus, retrieval, and evaluation metrics from SQLite if present."""
    cfg = settings or get_settings()
    readiness = check_backend_readiness()
    db_path: Path = cfg.resolved_sqlite_path

    if not db_path.exists():
        return WorkspaceSnapshot(db_initialized=False, readiness=readiness)

    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        if not _table_exists(conn, "documents"):
            return WorkspaceSnapshot(db_initialized=False, readiness=readiness)

        doc_rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
        documents = [dict(r) for r in doc_rows]
        indexed = [d for d in documents if d.get("status") == "indexed"]

        total_pages = sum(int(d.get("page_count") or 0) for d in indexed)
        total_chunks = sum(int(d.get("chunk_count") or 0) for d in indexed)
        total_tokens = sum(int(d.get("total_tokens") or 0) for d in indexed)

        chunk_tokens: list[dict[str, Any]] = []
        if _table_exists(conn, "chunks"):
            ct_rows = conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, d.filename, c.page_start, c.page_end, c.token_count, c.char_count
                FROM chunks c
                JOIN documents d ON c.doc_id = d.doc_id
                """
            ).fetchall()
            chunk_tokens = [dict(r) for r in ct_rows]

        total_queries = 0
        grounded_queries = 0
        avg_latency_ms: float | None = None
        recent_latencies: list[dict[str, Any]] = []
        if _table_exists(conn, "chat_messages"):
            msg_agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_answers,
                    COALESCE(SUM(CASE WHEN evidence_found = 1 THEN 1 ELSE 0 END), 0) AS grounded_answers,
                    AVG(embed_ms + retrieve_ms + rerank_ms + llm_ms) AS avg_total_ms
                FROM chat_messages
                WHERE role = 'assistant' AND mode = 'rag'
                """
            ).fetchone()
            if msg_agg:
                total_queries = int(msg_agg["total_answers"] or 0)
                grounded_queries = int(msg_agg["grounded_answers"] or 0)
                if msg_agg["avg_total_ms"] is not None and total_queries > 0:
                    avg_latency_ms = round(float(msg_agg["avg_total_ms"]), 1)

            lat_rows = conn.execute(
                """
                SELECT created_at, embed_ms, retrieve_ms, rerank_ms, llm_ms, evidence_found
                FROM chat_messages
                WHERE role = 'assistant' AND mode = 'rag'
                ORDER BY created_at DESC
                LIMIT 25
                """
            ).fetchall()
            recent_latencies = [dict(r) for r in reversed(lat_rows)]

        citation_hotspots: list[dict[str, Any]] = []
        if _table_exists(conn, "retrieval_traces"):
            cit_rows = conn.execute(
                """
                SELECT filename, page_start, COUNT(*) AS hit_count, AVG(rerank_score) AS avg_rerank
                FROM retrieval_traces
                WHERE used_in_context = 1
                GROUP BY filename, page_start
                ORDER BY hit_count DESC
                LIMIT 15
                """
            ).fetchall()
            citation_hotspots = [dict(r) for r in cit_rows]

        eval_runs: list[dict[str, Any]] = []
        if _table_exists(conn, "eval_runs"):
            run_rows = conn.execute("SELECT * FROM eval_runs ORDER BY created_at DESC").fetchall()
            for r in run_rows:
                case_rows = (
                    conn.execute(
                        """
                    SELECT metrics_json
                    FROM eval_results
                    WHERE run_id = ?
                    ORDER BY strategy, question
                    """,
                        (r["run_id"],),
                    ).fetchall()
                    if _table_exists(conn, "eval_results")
                    else []
                )
                eval_runs.append(
                    {
                        "run_id": r["run_id"],
                        "dataset_name": r["dataset_name"],
                        "strategies": json.loads(r["strategies_json"]),
                        "top_k": r["top_k"],
                        "summary_metrics": json.loads(r["summary_metrics_json"]),
                        "case_results": [json.loads(case["metrics_json"]) for case in case_rows],
                        "created_at": r["created_at"],
                    }
                )

        return WorkspaceSnapshot(
            db_initialized=True,
            documents=documents,
            total_documents=len(documents),
            indexed_documents=len(indexed),
            total_pages=total_pages,
            total_chunks=total_chunks,
            total_tokens=total_tokens,
            chunk_tokens=chunk_tokens,
            total_rag_queries=total_queries,
            grounded_queries=grounded_queries,
            avg_latency_ms=avg_latency_ms,
            recent_latencies=recent_latencies,
            citation_hotspots=citation_hotspots,
            eval_runs=eval_runs,
            readiness=readiness,
        )
    finally:
        conn.close()


def get_appearance_config() -> AppearanceConfig:
    """Return current session appearance settings."""
    raw = st.session_state.get("ui_appearance")
    if isinstance(raw, AppearanceConfig):
        return raw
    cfg = AppearanceConfig()
    st.session_state["ui_appearance"] = cfg
    return cfg


def set_appearance_config(cfg: AppearanceConfig) -> None:
    """Persist appearance preferences in session state."""
    st.session_state["ui_appearance"] = cfg


def get_model_preferences(settings: Settings) -> dict[str, Any]:
    """Return session model/retrieval overrides initialized from config.py."""
    if "ui_model_prefs" not in st.session_state:
        st.session_state["ui_model_prefs"] = {
            "ollama_model": settings.ollama_model,
            "ollama_base_url": settings.ollama_base_url,
            "temperature": settings.ollama_temperature,
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "retrieval_strategy": "hybrid",
            "top_k": settings.retrieval_final_top_k,
            "use_reranker": True,
        }
    return st.session_state["ui_model_prefs"]


def get_cached_ollama_probe(
    base_url: str, model: str, *, force_refresh: bool = False
) -> OllamaProbe:
    """Probe Ollama once per session (or refresh explicitly from Settings)."""
    key = "ollama_probe_cache"
    cached = st.session_state.get(key)
    if not force_refresh and isinstance(cached, OllamaProbe) and cached.configured_model == model:
        return cached
    probe = probe_ollama_status(base_url, model)
    st.session_state[key] = probe
    return probe


@st.cache_resource(show_spinner="Preparing document ingestion services...")
def _cached_document_ingestion_service(
    _settings: Settings,
) -> Any:
    from backend.factory import create_document_ingestion_service

    return create_document_ingestion_service(_settings)


def get_document_ingestion_service(settings: Settings | None = None) -> Any:
    """Return one session-cached ingestion service and its loaded embedding model."""
    return _cached_document_ingestion_service(settings or get_settings())


@st.cache_resource(show_spinner="Preparing the RAG retrieval pipeline...")
def _cached_rag_pipeline(
    _settings: Settings,
    preferences_json: str,
) -> Any:
    from backend.factory import create_rag_pipeline

    return create_rag_pipeline(
        _settings,
        preferences=json.loads(preferences_json),
    )


def get_rag_pipeline(
    settings: Settings | None = None,
    preferences: dict[str, Any] | None = None,
) -> Any:
    """Return the cached RAG pipeline, including its loaded retrieval models."""
    cfg = settings or get_settings()
    serialized_preferences = json.dumps(preferences or {}, sort_keys=True)
    return _cached_rag_pipeline(cfg, serialized_preferences)


@st.cache_resource(show_spinner="Preparing document summarization...")
def _cached_document_summarizer(
    _settings: Settings,
    preferences_json: str,
) -> Any:
    from backend.factory import create_document_summarizer

    return create_document_summarizer(
        _settings,
        preferences=json.loads(preferences_json),
    )


def get_document_summarizer(
    settings: Settings | None = None,
    preferences: dict[str, Any] | None = None,
) -> Any:
    """Return the cached document summarizer using current model preferences."""
    cfg = settings or get_settings()
    serialized_preferences = json.dumps(preferences or {}, sort_keys=True)
    return _cached_document_summarizer(cfg, serialized_preferences)
