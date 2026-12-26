"""Application configuration, constants, whitelists, and limits for RepoLens."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import FrozenSet, List

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_ENV_FILE = BACKEND_DIR / ".env"

JUNK_DIRECTORIES: FrozenSet[str] = frozenset(
    {
        ".git",
        "node_modules",
        "venv",
        ".venv",
        "dist",
        "build",
        "__pycache__",
        ".next",
        "vendor",
        "target",
    }
)

ALLOWED_EXTENSIONS: FrozenSet[str] = frozenset(
    {
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".cpp",
        ".c",
        ".h",
        ".java",
        ".go",
        ".rs",
        ".md",
        ".json",
        ".sql",
        ".yaml",
        ".yml",
        ".toml",
        ".html",
        ".css",
    }
)


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment variables or backend/.env."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # API Keys
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    openai_api_key: str = Field(default="", description="OpenAI API key for embeddings")
    github_token: str = Field(default="", description="Optional GitHub PAT for higher API rate limits")

    # Infrastructure
    redis_url: str = Field(default="redis://localhost:6379/0")
    qdrant_url: str = Field(default="local")
    qdrant_api_key: str = Field(default="", description="Optional API key for remote/cloud Qdrant")
    qdrant_local_path: str = Field(default="./qdrant_data")
    qdrant_collection_name: str = Field(default="repolens_chunks")
    healthcheck_timeout_seconds: float = Field(default=2.0, gt=0.0)

    # Runtime Models
    llm_provider: str = Field(default="gemini")
    llm_fast_model: str = Field(default="gemini-3.5-flash-lite")
    llm_pro_model: str = Field(default="gemini-2.5-pro")

    # Embeddings
    embedding_provider: str = Field(default="openai")
    embedding_model: str = Field(default="text-embedding-3-large")
    embedding_dim: int = Field(
        default=1024,
        gt=0,
        validation_alias=AliasChoices("EMBEDDING_DIM", "EMBEDDING_DIMENSIONS"),
    )
    sparse_embedding_model: str = Field(default="Qdrant/bm25")

    # Ingestion & Cache Limits (per SPEC.md)
    max_repo_size_kb: int = Field(default=102400, gt=0)  # 100 MB
    clone_timeout_seconds: int = Field(default=45, gt=0)
    local_repo_cache_dir: str = Field(default=".repolens_cache/repos")
    max_cached_repos: int = Field(default=15, ge=1)
    repo_cache_ttl_seconds: int = Field(default=7 * 24 * 3600, gt=0)  # 7 days
    qa_cache_ttl_seconds: int = Field(default=7 * 24 * 3600, gt=0)  # 7 days
    ingest_rate_limit_per_hour: int = Field(default=10, ge=1)
    max_file_size_bytes: int = Field(default=100 * 1024, gt=0)  # 100 KB

    # Chunking & Agent Limits
    max_ast_node_lines: int = Field(default=150, ge=20)
    embedding_batch_size: int = Field(default=64, ge=1, le=100)
    embedding_batch_max_tokens: int = Field(default=12000, ge=1000, le=50000)
    embedding_inter_batch_delay_seconds: float = Field(default=1.0, ge=0.0, le=30.0)
    max_agent_iterations: int = Field(default=5, ge=1, le=10)
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_retry_base_delay_seconds: float = Field(default=2.0, gt=0.0, le=60.0)

    # CORS
    cors_origins: str = Field(default="http://localhost:5173,http://127.0.0.1:5173")

    @field_validator("embedding_provider")
    @classmethod
    def validate_embedding_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"openai", "gemini"}:
            raise ValueError("EMBEDDING_PROVIDER must be 'openai' or 'gemini'")
        return normalized

    @property
    def EMBEDDING_DIM(self) -> int:
        """Configured dense embedding vector dimension for Qdrant."""
        return self.embedding_dim

    @property
    def embedding_dimensions(self) -> int:
        """Backward-compatible alias for embedding_dim."""
        return self.embedding_dim

    @property
    def cors_origins_list(self) -> List[str]:
        """Return non-empty CORS origins parsed from comma-separated string."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def is_qdrant_local(self) -> bool:
        """Return True when QDRANT_URL is blank or 'local' for embedded disk storage."""
        return self.qdrant_url.strip().lower() in {"", "local"}

    @property
    def resolved_qdrant_local_path(self) -> Path:
        """Resolve local Qdrant disk directory relative to backend directory if not absolute."""
        path = Path(self.qdrant_local_path)
        if path.is_absolute():
            return path
        return (BACKEND_DIR / path).resolve()

    @property
    def resolved_repo_cache_dir(self) -> Path:
        """Resolve local repository cache path relative to backend directory if not absolute."""
        path = Path(self.local_repo_cache_dir)
        if path.is_absolute():
            return path
        return (BACKEND_DIR / path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
