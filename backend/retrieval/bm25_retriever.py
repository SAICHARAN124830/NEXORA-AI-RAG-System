"""BM25 lexical retrieval over the persisted document chunk corpus."""

from __future__ import annotations

import re
from typing import Any

from rank_bm25 import BM25Okapi

from backend.ingestion.chunker import TextChunk

_TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.casefold())


class BM25Retriever:
    """In-memory BM25Okapi keyword index synchronized with stored chunks."""

    def __init__(self) -> None:
        self._chunks: list[TextChunk] = []
        self._index: BM25Okapi | None = None

    def rebuild(self, chunks: list[TextChunk]) -> None:
        """Build the lexical index from the current persisted chunk snapshot."""
        self._chunks = list(chunks)
        tokenized = [_tokenize(chunk.text) for chunk in self._chunks]
        self._index = BM25Okapi(tokenized) if tokenized and any(tokenized) else None

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return matching chunks ordered by BM25 relevance."""
        if top_k < 1:
            raise ValueError("top_k must be at least one.")
        terms = _tokenize(query)
        if not terms or self._index is None or (doc_ids is not None and not doc_ids):
            return []

        scores = self._index.get_scores(terms)
        allowed = set(doc_ids) if doc_ids is not None else None
        matching = [
            (index, float(score))
            for index, (chunk, score) in enumerate(zip(self._chunks, scores, strict=True))
            if (allowed is None or chunk.doc_id in allowed)
            and bool(set(terms).intersection(_tokenize(chunk.text)))
        ]
        matching.sort(key=lambda result: result[1], reverse=True)
        return [{"chunk": self._chunks[index], "score": score} for index, score in matching[:top_k]]
