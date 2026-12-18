"""Centralized configuration management for NEXORA AI.

Loads runtime parameters and optional secrets from environment variables and a
local `.env` file via `pydantic-settings`, validating chunk bounds, retrieval
parameters, and persistent directory paths.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Application-wide typed settings loaded from environment / `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application metadata
    app_name: str = "NEXORA AI"
    app_env: str = "development"
    log_level: str = "INFO"

    # Local LLM configuration (Ollama)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_timeout_seconds: int = Field(default=120, ge=10, le=600)
    ollama_temperature: float = Field(default=0.1, ge=0.0, le=1.5)

    # Embedding & cross-encoder reranking models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    embedding_device: str = "auto"
    embedding_batch_size: int = Field(default=32, ge=1, le=256)

    # Optional external secrets (never hardcoded; kept out of VCS)
    hf_token: SecretStr | None = None

    # Token-aware chunking parameters (bounded strictly between 300 and 800 tokens)
    chunk_min_tokens: int = Field(default=300, ge=300, le=800)
    chunk_target_tokens: int = Field(default=500, ge=300, le=800)
    chunk_max_tokens: int = Field(default=800, ge=300, le=800)
    chunk_overlap_tokens: int = Field(default=100, ge=0, le=300)

    # Hybrid retrieval & reranking parameters
    retrieval_top_k_dense: int = Field(default=20, ge=1, le=100)
    retrieval_top_k_bm25: int = Field(default=20, ge=1, le=100)
    retrieval_top_n_rerank: int = Field(default=15, ge=1, le=50)
    retrieval_final_top_k: int = Field(default=5, ge=1, le=20)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rrf_weight_dense: float = Field(default=0.55, ge=0.0, le=1.0)
    rrf_weight_bm25: float = Field(default=0.45, ge=0.0, le=1.0)

    # Evidence sufficiency thresholds for unsupported-query gating
    evidence_min_rerank_score: float = -2.5
    evidence_min_dense_score: float = Field(default=0.25, ge=-1.0, le=1.0)

    # Project paths
    documents_dir: str = "documents"
    assets_dir: str = "assets"
    database_dir: str = "database"
    chroma_db_dir: str = "database/chroma"
    sqlite_db_path: str = "database/nexora.db"
    chroma_collection_name: str = "nexora_chunks"

    @model_validator(mode="after")
    def validate_invariants(self) -> Settings:
        """Ensure chunk sizing and retrieval parameters remain mutually consistent."""
        if not (self.chunk_min_tokens <= self.chunk_target_tokens <= self.chunk_max_tokens):
            raise ValueError(
                "Chunk sizes must satisfy chunk_min_tokens <= chunk_target_tokens <= chunk_max_tokens."
            )
        if self.chunk_overlap_tokens >= self.chunk_min_tokens:
            raise ValueError("chunk_overlap_tokens must be strictly less than chunk_min_tokens.")
        if self.rrf_weight_dense + self.rrf_weight_bm25 <= 0:
            raise ValueError(
                "At least one of rrf_weight_dense or rrf_weight_bm25 must be positive."
            )
        if self.retrieval_final_top_k > self.retrieval_top_n_rerank:
            self.retrieval_top_n_rerank = self.retrieval_final_top_k
        return self

    def _resolve(self, raw_path: str) -> Path:
        path = Path(raw_path)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def resolved_documents_dir(self) -> Path:
        return self._resolve(self.documents_dir)

    @property
    def resolved_assets_dir(self) -> Path:
        return self._resolve(self.assets_dir)

    @property
    def resolved_database_dir(self) -> Path:
        return self._resolve(self.database_dir)

    @property
    def resolved_chroma_dir(self) -> Path:
        return self._resolve(self.chroma_db_dir)

    @property
    def resolved_sqlite_path(self) -> Path:
        return self._resolve(self.sqlite_db_path)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not already exist."""
        self.resolved_documents_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_assets_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_database_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_chroma_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_sqlite_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance and ensure storage directories exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings


def clear_settings_cache() -> None:
    """Reset the cached Settings singleton (useful for isolated tests)."""
    get_settings.cache_clear()
