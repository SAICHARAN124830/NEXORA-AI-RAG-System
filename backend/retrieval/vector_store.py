"""Persistent ChromaDB vector storage module.

Manages persistent ChromaDB collections, chunk vector insertion with document
and page metadata, metadata-filtered cosine search, and document deletion.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import chromadb

from backend.ingestion.chunker import TextChunk


class ChromaVectorStore:
    """Persistent ChromaDB wrapper for storing and querying dense chunk embeddings."""

    def __init__(
        self,
        persist_dir: Path | str,
        collection_name: str = "nexora_chunks",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Persist chunk text, provenance, and supplied vectors to ChromaDB."""
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding.")
        if not chunks:
            return

        dimensions = {len(vector) for vector in embeddings}
        if dimensions == {0} or len(dimensions) != 1:
            raise ValueError("Embeddings must have one consistent, non-zero dimension.")
        if any(not math.isfinite(float(value)) for vector in embeddings for value in vector):
            raise ValueError("Embeddings must contain only finite numbers.")

        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {
                    "doc_id": chunk.doc_id,
                    "filename": chunk.filename,
                    "chunk_index": chunk.chunk_index,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "page_numbers_json": json.dumps(chunk.page_numbers),
                    "token_count": chunk.token_count,
                    "char_count": chunk.char_count,
                }
                for chunk in chunks
            ],
            embeddings=embeddings,
        )

    def query(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 20,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Query nearest cosine neighbors, optionally scoped to document IDs."""
        if top_k < 1:
            raise ValueError("top_k must be at least one.")
        if not query_embedding or any(not math.isfinite(float(value)) for value in query_embedding):
            raise ValueError("query_embedding must contain finite values.")
        if doc_ids is not None and not doc_ids:
            return []

        count = self._collection.count()
        if count == 0:
            return []

        where = {"doc_id": {"$in": doc_ids}} if doc_ids is not None else None
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        matches: list[dict[str, Any]] = []
        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        for chunk_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances, strict=True
        ):
            chunk = TextChunk(
                chunk_id=chunk_id,
                doc_id=str(metadata["doc_id"]),
                filename=str(metadata["filename"]),
                chunk_index=int(metadata["chunk_index"]),
                page_start=int(metadata["page_start"]),
                page_end=int(metadata["page_end"]),
                page_numbers=json.loads(str(metadata["page_numbers_json"])),
                token_count=int(metadata["token_count"]),
                char_count=int(metadata["char_count"]),
                text=text,
            )
            matches.append({"chunk": chunk, "score": 1.0 - float(distance)})
        return matches

    def get_all_chunks(self) -> list[TextChunk]:
        """Load persisted chunk records for building the lexical retriever."""
        result = self._collection.get(include=["documents", "metadatas"])
        chunks: list[TextChunk] = []
        for chunk_id, text, metadata in zip(
            result["ids"],
            result["documents"],
            result["metadatas"],
            strict=True,
        ):
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    doc_id=str(metadata["doc_id"]),
                    filename=str(metadata["filename"]),
                    chunk_index=int(metadata["chunk_index"]),
                    page_start=int(metadata["page_start"]),
                    page_end=int(metadata["page_end"]),
                    page_numbers=json.loads(str(metadata["page_numbers_json"])),
                    token_count=int(metadata["token_count"]),
                    char_count=int(metadata["char_count"]),
                    text=text,
                )
            )
        return chunks

    def delete_document(self, doc_id: str) -> None:
        """Remove all persisted chunk vectors belonging to a document."""
        self._collection.delete(where={"doc_id": doc_id})
