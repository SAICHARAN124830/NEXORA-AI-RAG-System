"""Token-aware text chunking module (300–800 tokens with overlap).

Defines the chunk schema and splitter interface that partitions extracted PDF
pages into bounded token windows while preserving source page spans.
"""

from __future__ import annotations

import uuid

import tiktoken
from pydantic import BaseModel, Field

from backend.ingestion.pdf_extractor import PageContent


class TextChunk(BaseModel):
    """A token-bounded chunk mapped to exact source PDF page numbers."""

    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int = Field(ge=0)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    page_numbers: list[int] = Field(default_factory=list)
    token_count: int = Field(ge=1)
    char_count: int = Field(ge=1)
    text: str


class TokenChunker:
    """Splits page text into 300–800 token chunks with configurable overlap."""

    def __init__(
        self,
        *,
        min_tokens: int = 300,
        target_tokens: int = 500,
        max_tokens: int = 800,
        overlap_tokens: int = 100,
    ) -> None:
        if not (300 <= min_tokens <= target_tokens <= max_tokens <= 800):
            raise ValueError("Chunk bounds must stay within 300–800 tokens.")
        if not (0 <= overlap_tokens < min_tokens):
            raise ValueError("overlap_tokens must be in [0, min_tokens).")
        self.min_tokens = min_tokens
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self._encoding = tiktoken.get_encoding("cl100k_base")

    def chunk_pages(
        self,
        *,
        doc_id: str,
        filename: str,
        pages: list[PageContent],
    ) -> list[TextChunk]:
        """Split extracted pages into overlapping token windows with page spans."""
        page_tokens = [
            (page.page_number, self._encoding.encode(page.text, disallowed_special=()))
            for page in pages
            if page.text.strip()
        ]
        if not page_tokens:
            return []

        tokens: list[int] = []
        token_pages: list[int] = []
        for page_number, encoded in page_tokens:
            if tokens:
                separator = self._encoding.encode("\n\n")
                tokens.extend(separator)
                token_pages.extend([page_number] * len(separator))
            tokens.extend(encoded)
            token_pages.extend([page_number] * len(encoded))

        chunks: list[TextChunk] = []
        step = self.target_tokens - self.overlap_tokens
        start = 0
        while start < len(tokens):
            end = min(start + self.target_tokens, len(tokens))
            if end < len(tokens) and len(tokens) - end < self.min_tokens:
                adjusted_start = max(0, len(tokens) - self.max_tokens)
                if adjusted_start > start:
                    start = adjusted_start
                end = len(tokens)

            chunk_text = self._encoding.decode(tokens[start:end]).strip()
            if chunk_text:
                page_numbers = sorted(set(token_pages[start:end]))
                chunk_index = len(chunks)
                chunks.append(
                    TextChunk(
                        chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{chunk_index}")),
                        doc_id=doc_id,
                        filename=filename,
                        chunk_index=chunk_index,
                        page_start=page_numbers[0],
                        page_end=page_numbers[-1],
                        page_numbers=page_numbers,
                        token_count=end - start,
                        char_count=len(chunk_text),
                        text=chunk_text,
                    )
                )

            if end == len(tokens):
                break
            start += step

        return chunks
