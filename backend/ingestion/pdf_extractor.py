"""Page-preserving PDF text extraction module (PyMuPDF).

Defines the extraction domain models and interface for reading uploaded PDF
files page-by-page while retaining 1-indexed page numbers and scan diagnostics.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pymupdf
from pydantic import BaseModel, Field


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be opened, decrypted, or parsed."""


class PageContent(BaseModel):
    """Cleaned text and character/word statistics for a single PDF page."""

    page_number: int = Field(ge=1)
    text: str
    char_count: int = Field(ge=0)
    word_count: int = Field(ge=0)
    is_low_text: bool = False


class PDFExtractionResult(BaseModel):
    """Complete page-by-page extraction output for one PDF document."""

    filename: str
    sha256_hash: str
    page_count: int = Field(ge=0)
    pages: list[PageContent] = Field(default_factory=list)
    scanned_pages: list[int] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PDFExtractor:
    """Extracts text and page metadata from PDF documents using PyMuPDF."""

    def __init__(self, low_text_char_threshold: int = 25) -> None:
        self.low_text_char_threshold = low_text_char_threshold

    def extract(
        self,
        pdf_path: Path | str | bytes,
        *,
        filename: str | None = None,
    ) -> PDFExtractionResult:
        """Extract cleaned text per 1-indexed page from a PDF file.

        Byte input supports in-memory web uploads without creating temporary files.
        Low-text pages are reported for OCR follow-up; this extractor does not
        claim to read scanned images.
        """
        if self.low_text_char_threshold < 0:
            raise ValueError("low_text_char_threshold must be non-negative.")

        if isinstance(pdf_path, bytes):
            payload = pdf_path
            source_name = filename or "uploaded.pdf"
        else:
            source = Path(pdf_path)
            source_name = filename or source.name
            try:
                payload = source.read_bytes()
            except OSError as exc:
                raise PDFExtractionError(f"Unable to read PDF '{source}': {exc}") from exc

        if not payload:
            raise PDFExtractionError(f"PDF '{source_name}' is empty.")

        try:
            with pymupdf.open(stream=payload, filetype="pdf") as document:
                raw_metadata = document.metadata or {}
                metadata = {
                    str(key): str(value) for key, value in raw_metadata.items() if value is not None
                }
                metadata["is_encrypted"] = bool(document.is_encrypted)
                metadata["file_size_bytes"] = len(payload)

                pages: list[PageContent] = []
                scanned_pages: list[int] = []
                for page_number, page in enumerate(document, start=1):
                    text = " ".join(page.get_text("text").split())
                    char_count = len(text)
                    is_low_text = char_count < self.low_text_char_threshold
                    pages.append(
                        PageContent(
                            page_number=page_number,
                            text=text,
                            char_count=char_count,
                            word_count=len(text.split()),
                            is_low_text=is_low_text,
                        )
                    )
                    if is_low_text:
                        scanned_pages.append(page_number)
        except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError, ValueError) as exc:
            raise PDFExtractionError(f"Unable to parse PDF '{source_name}': {exc}") from exc

        return PDFExtractionResult(
            filename=source_name,
            sha256_hash=hashlib.sha256(payload).hexdigest(),
            page_count=len(pages),
            pages=pages,
            scanned_pages=scanned_pages,
            metadata=metadata,
        )
