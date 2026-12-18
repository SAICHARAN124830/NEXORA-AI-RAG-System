"""Duplicate-safe orchestration for multi-PDF ingestion and document removal."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from backend.embeddings.embedder import Embedder
from backend.ingestion.chunker import TokenChunker
from backend.ingestion.pdf_extractor import PDFExtractor
from backend.retrieval.vector_store import ChromaVectorStore
from database.sqlite_manager import DocumentAlreadyProcessingError, SQLiteManager


class DocumentIngestionError(Exception):
    """Raised when an uploaded PDF contains no indexable text."""


@dataclass(frozen=True)
class IngestedDocument:
    """Outcome for a single upload in a multi-document ingestion request."""

    doc_id: str
    filename: str
    status: str
    page_count: int = 0
    chunk_count: int = 0
    duplicate: bool = False
    error_message: str | None = None


class DocumentIngestionService:
    """Extract, chunk, embed, and persist uploaded PDFs in the document corpus."""

    def __init__(
        self,
        *,
        documents_dir: Path | str,
        extractor: PDFExtractor,
        chunker: TokenChunker,
        embedder: Embedder,
        vector_store: ChromaVectorStore,
        database: SQLiteManager,
    ) -> None:
        self.documents_dir = Path(documents_dir)
        self.extractor = extractor
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store
        self.database = database
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.database.initialize()

    def ingest_documents(
        self,
        uploads: Iterable[tuple[str, bytes]],
    ) -> list[IngestedDocument]:
        """Ingest multiple named PDF byte streams, isolating failures per file."""
        results: list[IngestedDocument] = []
        for filename, payload in uploads:
            results.append(self._ingest_one(filename, payload))
        return results

    def _ingest_one(self, filename: str, payload: bytes) -> IngestedDocument:
        safe_filename = Path(filename).name
        digest = hashlib.sha256(payload).hexdigest()
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"nexora:{digest}"))
        existing = self.database.get_document_by_hash(digest)
        if existing and existing["status"] == "indexed":
            return IngestedDocument(
                doc_id=str(existing["doc_id"]),
                filename=str(existing["filename"]),
                status="indexed",
                page_count=int(existing["page_count"]),
                chunk_count=int(existing["chunk_count"]),
                duplicate=True,
            )
        if existing and existing["status"] == "processing":
            return IngestedDocument(
                doc_id=str(existing["doc_id"]),
                filename=str(existing["filename"]),
                status="processing",
                duplicate=True,
                error_message="This document is already being ingested.",
            )

        pdf_path = self.documents_dir / f"{doc_id}.pdf"
        try:
            self.database.start_document(
                doc_id=doc_id,
                filename=safe_filename,
                file_path=str(pdf_path),
                sha256_hash=digest,
                file_size_bytes=len(payload),
            )
        except DocumentAlreadyProcessingError as exc:
            return IngestedDocument(
                doc_id=doc_id,
                filename=safe_filename,
                status="processing",
                duplicate=True,
                error_message=str(exc),
            )
        vector_write_started = False
        pdf_preexisted = pdf_path.exists()
        try:
            if Path(safe_filename).suffix.lower() != ".pdf":
                raise DocumentIngestionError("Only PDF files can be ingested.")
            if not payload:
                raise DocumentIngestionError("The uploaded PDF is empty.")

            extraction = self.extractor.extract(payload, filename=safe_filename)
            if extraction.page_count == 0:
                raise DocumentIngestionError("The PDF contains no pages.")
            chunks = self.chunker.chunk_pages(
                doc_id=doc_id,
                filename=safe_filename,
                pages=extraction.pages,
            )
            if not chunks:
                scanned = ", ".join(str(page) for page in extraction.scanned_pages)
                detail = f" Scanned/low-text pages: {scanned}." if scanned else ""
                raise DocumentIngestionError(
                    "No searchable text was found; OCR is not enabled." + detail
                )

            embeddings = self.embedder.embed_texts([chunk.text for chunk in chunks])
            if len(embeddings) != len(chunks):
                raise ValueError("The embedding model did not return one vector per chunk.")

            temporary_path = pdf_path.with_suffix(".pdf.tmp")
            temporary_path.write_bytes(payload)
            temporary_path.replace(pdf_path)
            vector_write_started = True
            self.vector_store.add_chunks(chunks, embeddings)
            self.database.mark_document_indexed(
                doc_id,
                chunks,
                page_count=extraction.page_count,
                metadata={
                    **extraction.metadata,
                    "scanned_pages": extraction.scanned_pages,
                    "sha256_hash": extraction.sha256_hash,
                },
            )
        except Exception as exc:
            cleanup_errors: list[str] = []
            if vector_write_started:
                try:
                    self.vector_store.delete_document(doc_id)
                except Exception as cleanup_exc:
                    cleanup_errors.append(f"vector cleanup failed: {cleanup_exc}")
            if not pdf_preexisted:
                pdf_path.unlink(missing_ok=True)
                pdf_path.with_suffix(".pdf.tmp").unlink(missing_ok=True)
            error_message = str(exc) or exc.__class__.__name__
            if cleanup_errors:
                error_message = f"{error_message}; {'; '.join(cleanup_errors)}"
            self.database.mark_document_failed(doc_id, error_message)
            return IngestedDocument(
                doc_id=doc_id,
                filename=safe_filename,
                status="failed",
                error_message=error_message,
            )

        return IngestedDocument(
            doc_id=doc_id,
            filename=safe_filename,
            status="indexed",
            page_count=extraction.page_count,
            chunk_count=len(chunks),
        )

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document's vectors, relational records, and stored PDF."""
        document = self.database.get_document_by_id(doc_id)
        if document is None:
            return False
        pdf_path = Path(str(document["file_path"]))
        try:
            pdf_path.resolve().relative_to(self.documents_dir.resolve())
        except ValueError as exc:
            raise ValueError(
                "Stored PDF path is outside the configured documents directory."
            ) from exc

        self.vector_store.delete_document(doc_id)
        deleted = self.database.delete_document(doc_id)
        if deleted is None:
            return False
        if pdf_path.exists():
            pdf_path.unlink()
        return True
