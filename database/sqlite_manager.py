"""SQLite persistence for documents, chunks, chats, retrieval traces, and evaluations."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.ingestion.chunker import TextChunk

SCHEMA_TABLES = (
    "documents",
    "chunks",
    "chat_sessions",
    "chat_messages",
    "retrieval_traces",
    "eval_runs",
    "eval_results",
)


class DocumentAlreadyProcessingError(Exception):
    """Raised when another request already owns ingestion for the same PDF."""


class SQLiteManager:
    """Relational SQLite repository for the NEXORA AI corpus and telemetry."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.db_path), timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create the application schema and indexes, preserving existing records."""
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    sha256_hash TEXT NOT NULL UNIQUE,
                    file_size_bytes INTEGER NOT NULL DEFAULT 0,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    page_start INTEGER NOT NULL,
                    page_end INTEGER NOT NULL,
                    page_numbers_json TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    UNIQUE(doc_id, chunk_index)
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_messages (
                    message_id TEXT PRIMARY KEY,
                    session_id TEXT REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'rag',
                    evidence_found INTEGER NOT NULL DEFAULT 0,
                    embed_ms REAL NOT NULL DEFAULT 0,
                    retrieve_ms REAL NOT NULL DEFAULT 0,
                    rerank_ms REAL NOT NULL DEFAULT 0,
                    llm_ms REAL NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS retrieval_traces (
                    trace_id TEXT PRIMARY KEY,
                    message_id TEXT REFERENCES chat_messages(message_id) ON DELETE CASCADE,
                    chunk_id TEXT,
                    doc_id TEXT,
                    filename TEXT NOT NULL,
                    page_start INTEGER NOT NULL,
                    dense_score REAL,
                    bm25_score REAL,
                    rerank_score REAL,
                    used_in_context INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    dataset_name TEXT NOT NULL,
                    strategies_json TEXT NOT NULL,
                    top_k INTEGER NOT NULL,
                    summary_metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS eval_results (
                    result_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
                    question TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    metrics_json TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    def get_document_by_hash(self, sha256_hash: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE sha256_hash = ?",
                (sha256_hash,),
            ).fetchone()
            return dict(row) if row is not None else None

    def get_document_by_id(self, doc_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def start_document(
        self,
        *,
        doc_id: str,
        filename: str,
        file_path: str,
        sha256_hash: str,
        file_size_bytes: int,
    ) -> None:
        now = self._now()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT doc_id, status FROM documents WHERE sha256_hash = ?",
                (sha256_hash,),
            ).fetchone()
            if existing is not None and existing["doc_id"] != doc_id:
                raise ValueError("A document with this content hash already has a different ID.")
            if existing is not None and existing["status"] == "processing":
                raise DocumentAlreadyProcessingError(
                    f"Document '{filename}' is already being ingested."
                )
            connection.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, file_path, sha256_hash, file_size_bytes,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'processing', ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename = excluded.filename,
                    file_path = excluded.file_path,
                    file_size_bytes = excluded.file_size_bytes,
                    status = 'processing',
                    error_message = NULL,
                    updated_at = excluded.updated_at
                """,
                (doc_id, filename, file_path, sha256_hash, file_size_bytes, now, now),
            )

    def mark_document_failed(self, doc_id: str, error_message: str) -> None:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE documents
                SET status = 'failed', error_message = ?, updated_at = ?
                WHERE doc_id = ?
                """,
                (error_message, self._now(), doc_id),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"Cannot mark missing document '{doc_id}' as failed.")

    def mark_document_indexed(
        self,
        doc_id: str,
        chunks: list[TextChunk],
        *,
        page_count: int,
        metadata: dict[str, Any],
    ) -> None:
        now = self._now()
        with self._connect() as connection:
            document = connection.execute(
                "SELECT 1 FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            if document is None:
                raise ValueError(f"Cannot index chunks for missing document '{doc_id}'.")
            connection.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            connection.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, chunk_index, page_start, page_end,
                    page_numbers_json, token_count, char_count, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.chunk_index,
                        chunk.page_start,
                        chunk.page_end,
                        json.dumps(chunk.page_numbers),
                        chunk.token_count,
                        chunk.char_count,
                        chunk.text,
                    )
                    for chunk in chunks
                ],
            )
            cursor = connection.execute(
                """
                UPDATE documents
                SET page_count = ?, chunk_count = ?, total_tokens = ?,
                    metadata_json = ?, status = 'indexed', error_message = NULL,
                    updated_at = ?
                WHERE doc_id = ?
                """,
                (
                    page_count,
                    len(chunks),
                    sum(chunk.token_count for chunk in chunks),
                    json.dumps(metadata, ensure_ascii=False),
                    now,
                    doc_id,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"Cannot update missing document '{doc_id}'.")

    def get_chunks(self, doc_ids: list[str] | None = None) -> list[TextChunk]:
        with self._connect() as connection:
            if doc_ids is not None and not doc_ids:
                return []
            if doc_ids is None:
                rows = connection.execute(
                    """
                    SELECT c.*, d.filename
                    FROM chunks c JOIN documents d ON c.doc_id = d.doc_id
                    ORDER BY c.doc_id, c.chunk_index
                    """
                ).fetchall()
            else:
                placeholders = ",".join("?" for _ in doc_ids)
                rows = connection.execute(
                    f"""
                    SELECT c.*, d.filename
                    FROM chunks c JOIN documents d ON c.doc_id = d.doc_id
                    WHERE c.doc_id IN ({placeholders})
                    ORDER BY c.doc_id, c.chunk_index
                    """,
                    doc_ids,
                ).fetchall()
        return [
            TextChunk(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                filename=row["filename"],
                chunk_index=row["chunk_index"],
                page_start=row["page_start"],
                page_end=row["page_end"],
                page_numbers=json.loads(row["page_numbers_json"]),
                token_count=row["token_count"],
                char_count=row["char_count"],
                text=row["text"],
            )
            for row in rows
        ]

    def delete_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            if row is None:
                return None
            document = dict(row)
            connection.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return document

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
            return [dict(row) for row in rows]

    def record_rag_interaction(
        self,
        *,
        session_id: str,
        question: str,
        answer: str,
        evidence_found: bool,
        embed_ms: float,
        retrieve_ms: float,
        rerank_ms: float,
        llm_ms: float,
        retrieval_traces: list[dict[str, Any]],
    ) -> None:
        """Persist a real RAG exchange and its retrieved source telemetry."""
        self.initialize()
        now = self._now()
        user_message_id = str(uuid.uuid4())
        assistant_message_id = str(uuid.uuid4())
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO chat_sessions (session_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET updated_at = excluded.updated_at
                """,
                (session_id, question[:120], now, now),
            )
            connection.executemany(
                """
                INSERT INTO chat_messages (
                    message_id, session_id, role, content, mode, evidence_found,
                    embed_ms, retrieve_ms, rerank_ms, llm_ms, created_at
                ) VALUES (?, ?, ?, ?, 'rag', ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        user_message_id,
                        session_id,
                        "user",
                        question,
                        0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        now,
                    ),
                    (
                        assistant_message_id,
                        session_id,
                        "assistant",
                        answer,
                        int(evidence_found),
                        embed_ms,
                        retrieve_ms,
                        rerank_ms,
                        llm_ms,
                        now,
                    ),
                ],
            )
            connection.executemany(
                """
                INSERT INTO retrieval_traces (
                    trace_id, message_id, chunk_id, doc_id, filename, page_start,
                    dense_score, bm25_score, rerank_score, used_in_context, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(uuid.uuid4()),
                        assistant_message_id,
                        trace["chunk_id"],
                        trace["doc_id"],
                        trace["filename"],
                        trace["page_start"],
                        trace.get("dense_score"),
                        trace.get("bm25_score"),
                        trace.get("rerank_score"),
                        int(bool(trace.get("used_in_context"))),
                        now,
                    )
                    for trace in retrieval_traces
                ],
            )

    def save_evaluation_run(
        self,
        *,
        run_id: str,
        dataset_name: str,
        strategies: list[str],
        top_k: int,
        summary_metrics: dict[str, dict[str, Any]],
        case_results: list[dict[str, Any]],
    ) -> None:
        """Persist an evaluation scorecard and its per-question measured results."""
        self.initialize()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO eval_runs (
                    run_id, dataset_name, strategies_json, top_k,
                    summary_metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    dataset_name,
                    json.dumps(strategies),
                    top_k,
                    json.dumps(summary_metrics, ensure_ascii=False),
                    self._now(),
                ),
            )
            connection.executemany(
                """
                INSERT INTO eval_results (result_id, run_id, question, strategy, metrics_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(uuid.uuid4()),
                        run_id,
                        result["question"],
                        result["strategy"],
                        json.dumps(result, ensure_ascii=False),
                    )
                    for result in case_results
                ],
            )
