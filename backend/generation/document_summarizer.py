"""Grounded map-reduce summaries over persisted, page-aware document chunks."""

from __future__ import annotations

from time import perf_counter

from pydantic import BaseModel

from backend.generation.llm_generator import LLMGenerator
from backend.ingestion.chunker import TextChunk
from database.sqlite_manager import SQLiteManager


class DocumentSummary(BaseModel):
    """Generated summary with the real corpus coverage and model metadata."""

    doc_id: str
    filename: str
    summary: str
    chunk_count: int
    source_pages: list[int]
    model_name: str
    latency_ms: float


class DocumentSummarizer:
    """Summarize an indexed PDF using bounded groups of its persisted chunks."""

    def __init__(
        self,
        *,
        database: SQLiteManager,
        generator: LLMGenerator,
        chunks_per_pass: int = 4,
    ) -> None:
        if chunks_per_pass < 1:
            raise ValueError("chunks_per_pass must be at least one.")
        self.database = database
        self.generator = generator
        self.chunks_per_pass = chunks_per_pass

    def summarize(self, doc_id: str) -> DocumentSummary:
        """Create a grounded hierarchical summary for one indexed document."""
        document = self.database.get_document_by_id(doc_id)
        if document is None or document.get("status") != "indexed":
            raise ValueError("The selected document is missing or is not indexed.")
        chunks = self.database.get_chunks([doc_id])
        if not chunks:
            raise ValueError("The selected indexed document has no searchable text chunks.")

        pages = sorted({page for chunk in chunks for page in chunk.page_numbers})
        passes = [
            self._format_chunks(chunks[start : start + self.chunks_per_pass])
            for start in range(0, len(chunks), self.chunks_per_pass)
        ]
        started = perf_counter()
        if len(passes) == 1:
            summary = self.generator.summarize_source_text(
                passes[0],
                purpose=(
                    "Write a concise executive summary followed by the most important key points."
                ),
            )
        else:
            summaries = [
                self.generator.summarize_source_text(
                    text,
                    purpose=(
                        "Summarize this section in at most 120 words, preserving its key claims "
                        "and qualifications."
                    ),
                )
                for text in passes
            ]
            reduction_group_size = max(2, self.chunks_per_pass)
            while len(summaries) > 1:
                groups = [
                    summaries[start : start + reduction_group_size]
                    for start in range(0, len(summaries), reduction_group_size)
                ]
                is_final = len(groups) == 1
                summaries = [
                    self.generator.summarize_source_text(
                        "\n\n".join(group),
                        purpose=(
                            "Synthesize a concise executive summary and key points for the whole "
                            "document, retaining meaningful differences."
                            if is_final
                            else "Consolidate these section summaries in at most 120 words."
                        ),
                    )
                    for group in groups
                ]
            summary = summaries[0]

        return DocumentSummary(
            doc_id=doc_id,
            filename=str(document["filename"]),
            summary=summary,
            chunk_count=len(chunks),
            source_pages=pages,
            model_name=self.generator.model,
            latency_ms=round((perf_counter() - started) * 1000, 1),
        )

    @staticmethod
    def _format_chunks(chunks: list[TextChunk]) -> str:
        return "\n\n".join(
            f"[{chunk.filename}; pages {', '.join(map(str, chunk.page_numbers))}]\n{chunk.text}"
            for chunk in chunks
        )
