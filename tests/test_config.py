"""Stage 1 verification tests for centralized configuration, structure, and clean interfaces."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import pytest
from pydantic import SecretStr

from config import PROJECT_ROOT, Settings, clear_settings_cache, get_settings


def test_required_stage1_paths_exist() -> None:
    expected_dirs = [
        "frontend",
        "backend",
        "backend/ingestion",
        "backend/embeddings",
        "backend/retrieval",
        "backend/generation",
        "backend/evaluation",
        "database",
        "tests",
        "assets",
        "documents",
    ]
    for rel_dir in expected_dirs:
        assert (PROJECT_ROOT / rel_dir).is_dir(), f"Missing folder: {rel_dir}"

    expected_files = [
        "app.py",
        "config.py",
        "requirements.txt",
        "README.md",
        ".gitignore",
        ".env.example",
    ]
    for rel_file in expected_files:
        assert (PROJECT_ROOT / rel_file).is_file(), f"Missing file: {rel_file}"


def test_settings_defaults_and_chunk_bounds(tmp_path: Path) -> None:
    clear_settings_cache()
    settings = Settings(
        documents_dir=str(tmp_path / "docs"),
        assets_dir=str(tmp_path / "assets"),
        database_dir=str(tmp_path / "db"),
        chroma_db_dir=str(tmp_path / "db" / "chroma"),
        sqlite_db_path=str(tmp_path / "db" / "nexora.db"),
        hf_token=SecretStr("test-secret-token"),
    )
    settings.ensure_directories()

    assert (
        300
        <= settings.chunk_min_tokens
        <= settings.chunk_target_tokens
        <= settings.chunk_max_tokens
        <= 800
    )
    assert settings.chunk_overlap_tokens < settings.chunk_min_tokens
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.chunk_overlap_tokens == 100
    assert settings.resolved_documents_dir.is_dir()
    assert settings.resolved_chroma_dir.is_dir()
    assert "test-secret-token" not in repr(settings)


def test_settings_rejects_invalid_chunk_bounds() -> None:
    with pytest.raises(ValueError):
        Settings(chunk_min_tokens=550, chunk_target_tokens=400, chunk_max_tokens=700)

    with pytest.raises(ValueError):
        Settings(chunk_min_tokens=300, chunk_overlap_tokens=300)


def test_gitignore_protects_secrets_and_documents() -> None:
    gitignore_text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore_text
    assert "!.env.example" in gitignore_text
    assert "documents/*" in gitignore_text


def test_backend_modules_import_with_public_interfaces() -> None:
    modules = [
        "app",
        "config",
        "frontend",
        "frontend.styles",
        "frontend.components",
        "backend",
        "backend.ingestion",
        "backend.ingestion.pdf_extractor",
        "backend.ingestion.chunker",
        "backend.embeddings",
        "backend.embeddings.embedder",
        "backend.retrieval",
        "backend.retrieval.vector_store",
        "backend.retrieval.bm25_retriever",
        "backend.retrieval.hybrid_retriever",
        "backend.retrieval.reranker",
        "backend.generation",
        "backend.generation.llm_generator",
        "backend.evaluation",
        "backend.evaluation.evaluator",
        "database",
        "database.sqlite_manager",
    ]
    for mod in modules:
        import_module(mod)

    from backend.embeddings.embedder import Embedder
    from backend.evaluation.evaluator import RAGEvaluator
    from backend.generation.llm_generator import LLMGenerator
    from backend.ingestion.chunker import TokenChunker
    from backend.ingestion.pdf_extractor import PDFExtractor
    from backend.retrieval.bm25_retriever import BM25Retriever
    from backend.retrieval.hybrid_retriever import HybridRetriever
    from backend.retrieval.reranker import CrossEncoderReranker
    from backend.retrieval.vector_store import ChromaVectorStore

    assert callable(PDFExtractor.extract)
    assert callable(TokenChunker.chunk_pages)
    assert callable(Embedder.embed_texts)
    assert callable(ChromaVectorStore.add_chunks)
    assert callable(BM25Retriever.search)
    assert callable(HybridRetriever.retrieve)
    assert callable(CrossEncoderReranker.rerank)
    assert callable(LLMGenerator.generate_grounded_answer)
    assert callable(RAGEvaluator.evaluate)


def test_get_settings_returns_cached_singleton(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCUMENTS_DIR", str(tmp_path / "docs"))
    monkeypatch.setenv("ASSETS_DIR", str(tmp_path / "assets"))
    monkeypatch.setenv("DATABASE_DIR", str(tmp_path / "db"))
    monkeypatch.setenv("CHROMA_DB_DIR", str(tmp_path / "db" / "chroma"))
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "db" / "nexora.db"))
    clear_settings_cache()

    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2
    clear_settings_cache()
