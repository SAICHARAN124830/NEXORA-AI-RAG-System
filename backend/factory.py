"""Construct fully wired backend services from application settings."""

from __future__ import annotations

from typing import Any

from backend.embeddings.embedder import Embedder
from backend.generation.document_summarizer import DocumentSummarizer
from backend.generation.llm_generator import LLMGenerator
from backend.ingestion.chunker import TokenChunker
from backend.ingestion.pdf_extractor import PDFExtractor
from backend.ingestion.service import DocumentIngestionService
from backend.rag_pipeline import RAGPipeline
from backend.retrieval.bm25_retriever import BM25Retriever
from backend.retrieval.hybrid_retriever import HybridRetriever
from backend.retrieval.reranker import CrossEncoderReranker
from backend.retrieval.vector_store import ChromaVectorStore
from config import Settings, get_settings
from database.sqlite_manager import SQLiteManager


def _hf_token(settings: Settings) -> str | None:
    return settings.hf_token.get_secret_value() if settings.hf_token else None


def create_document_ingestion_service(
    settings: Settings | None = None,
) -> DocumentIngestionService:
    """Create the PDF ingestion service and its persistent local stores."""
    cfg = settings or get_settings()
    database = SQLiteManager(cfg.resolved_sqlite_path)
    vector_store = ChromaVectorStore(
        cfg.resolved_chroma_dir,
        cfg.chroma_collection_name,
    )
    return DocumentIngestionService(
        documents_dir=cfg.resolved_documents_dir,
        extractor=PDFExtractor(),
        chunker=TokenChunker(
            min_tokens=cfg.chunk_min_tokens,
            target_tokens=cfg.chunk_target_tokens,
            max_tokens=cfg.chunk_max_tokens,
            overlap_tokens=cfg.chunk_overlap_tokens,
        ),
        embedder=Embedder(
            cfg.embedding_model,
            device=cfg.embedding_device,
            batch_size=cfg.embedding_batch_size,
            hf_token=_hf_token(cfg),
        ),
        vector_store=vector_store,
        database=database,
    )


def create_rag_pipeline(
    settings: Settings | None = None,
    *,
    preferences: dict[str, Any] | None = None,
) -> RAGPipeline:
    """Create hybrid retrieval, reranking, and Ollama answer generation."""
    cfg = settings or get_settings()
    prefs = preferences or {}
    database = SQLiteManager(cfg.resolved_sqlite_path)
    database.initialize()
    vector_store = ChromaVectorStore(
        cfg.resolved_chroma_dir,
        cfg.chroma_collection_name,
    )
    embedder = Embedder(
        cfg.embedding_model,
        device=cfg.embedding_device,
        batch_size=cfg.embedding_batch_size,
        hf_token=_hf_token(cfg),
    )
    bm25 = BM25Retriever()
    bm25.rebuild(database.get_chunks())
    retriever = HybridRetriever(
        rrf_k=cfg.rrf_k,
        weight_dense=cfg.rrf_weight_dense,
        weight_bm25=cfg.rrf_weight_bm25,
        embedder=embedder,
        vector_store=vector_store,
        bm25_retriever=bm25,
    )
    reranker = CrossEncoderReranker(
        cfg.reranker_model,
        device=cfg.embedding_device,
        hf_token=_hf_token(cfg),
    )
    generator = LLMGenerator(
        base_url=str(prefs.get("ollama_base_url", cfg.ollama_base_url)),
        model=str(prefs.get("ollama_model", cfg.ollama_model)),
        temperature=float(prefs.get("temperature", cfg.ollama_temperature)),
        timeout_seconds=cfg.ollama_timeout_seconds,
    )
    return RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        min_rerank_score=cfg.evidence_min_rerank_score,
        database=database,
    )


def create_document_summarizer(
    settings: Settings | None = None,
    *,
    preferences: dict[str, Any] | None = None,
) -> DocumentSummarizer:
    """Create a summary service over persisted PDF chunks and configured Ollama."""
    cfg = settings or get_settings()
    prefs = preferences or {}
    database = SQLiteManager(cfg.resolved_sqlite_path)
    database.initialize()
    generator = LLMGenerator(
        base_url=str(prefs.get("ollama_base_url", cfg.ollama_base_url)),
        model=str(prefs.get("ollama_model", cfg.ollama_model)),
        temperature=float(prefs.get("temperature", cfg.ollama_temperature)),
        timeout_seconds=cfg.ollama_timeout_seconds,
    )
    return DocumentSummarizer(database=database, generator=generator)
