"""Unit tests for Stage 1: configuration, health checks, and core client behavior."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.config import ALLOWED_EXTENSIONS, JUNK_DIRECTORIES, Settings, get_settings
from backend.main import app


@pytest.fixture
def client() -> TestClient:
    """Create FastAPI TestClient."""
    return TestClient(app)


def test_settings_defaults_and_no_hardcoded_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default limits, whitelists, and empty secret defaults."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    settings = Settings(_env_file=None)
    assert settings.gemini_api_key == ""
    assert settings.openai_api_key == ""
    assert settings.github_token == ""
    assert settings.llm_fast_model == "gemini-3.5-flash-lite"
    assert settings.llm_pro_model == "gemini-2.5-pro"
    assert settings.embedding_model == "text-embedding-3-large"
    assert settings.embedding_dimensions == 1024
    assert settings.max_repo_size_kb == 102400
    assert settings.clone_timeout_seconds == 45
    assert settings.max_cached_repos == 15
    assert settings.max_agent_iterations == 5
    assert ".py" in ALLOWED_EXTENSIONS
    assert ".tsx" in ALLOWED_EXTENSIONS
    assert "node_modules" in JUNK_DIRECTORIES
    assert ".git" in JUNK_DIRECTORIES


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify runtime models, embedding dimensions, and CORS are configurable via env."""
    monkeypatch.setenv("LLM_FAST_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-004")
    monkeypatch.setenv("EMBEDDING_DIM", "768")
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:3000, https://example.com")

    settings = Settings(_env_file=None)
    assert settings.llm_fast_model == "gemini-2.5-flash-lite"
    assert settings.embedding_provider == "gemini"
    assert settings.embedding_model == "text-embedding-004"
    assert settings.EMBEDDING_DIM == 768
    assert settings.embedding_dimensions == 768
    assert settings.cors_origins_list == ["http://localhost:3000", "https://example.com"]


def test_settings_invalid_embedding_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify invalid embedding provider raises a validation error."""
    monkeypatch.setenv("EMBEDDING_PROVIDER", "unsupported")
    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER"):
        Settings(_env_file=None)


def test_health_all_services_ok(client: TestClient) -> None:
    """GET /health returns 200 and ok status when both Redis and Qdrant are healthy."""
    with (
        patch("backend.main.check_redis_health", new=AsyncMock(return_value=(True, "connected"))),
        patch("backend.main.check_qdrant_health", new=AsyncMock(return_value=(True, "connected"))),
    ):
        response = client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data == {
        "status": "ok",
        "service": "repolens-backend",
        "redis": {"ok": True, "detail": "connected"},
        "qdrant": {"ok": True, "detail": "connected"},
    }


def test_health_redis_down_returns_503(client: TestClient) -> None:
    """GET /health returns 503 degraded when Redis is unreachable."""
    with (
        patch(
            "backend.main.check_redis_health",
            new=AsyncMock(return_value=(False, "connection error: Connection refused")),
        ),
        patch("backend.main.check_qdrant_health", new=AsyncMock(return_value=(True, "connected"))),
    ):
        response = client.get("/health")

    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["redis"]["ok"] is False
    assert "Connection refused" in data["redis"]["detail"]
    assert data["qdrant"]["ok"] is True


def test_health_qdrant_down_returns_503(client: TestClient) -> None:
    """GET /health returns 503 degraded when Qdrant is unreachable."""
    with (
        patch("backend.main.check_redis_health", new=AsyncMock(return_value=(True, "connected"))),
        patch(
            "backend.main.check_qdrant_health",
            new=AsyncMock(return_value=(False, "connection error: timeout")),
        ),
    ):
        response = client.get("/health")

    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["redis"]["ok"] is True
    assert data["qdrant"]["ok"] is False
    assert "timeout" in data["qdrant"]["detail"]


def test_get_settings_is_cached() -> None:
    """Verify get_settings returns a cached singleton."""
    assert get_settings() is get_settings()
