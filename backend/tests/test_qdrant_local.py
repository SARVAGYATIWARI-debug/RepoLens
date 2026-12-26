"""Tests for local embedded Qdrant disk storage mode and remote QDRANT_URL compatibility."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from qdrant_client import models

from backend.config import Settings
from backend.core.qdrant_client import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    check_qdrant_health,
    close_all_local_qdrant_clients,
    close_qdrant_client,
    create_qdrant_client,
    ensure_repolens_collection,
    fetch_existing_point_ids,
    hybrid_search,
    update_points_commit_sha,
    upsert_points_batch,
)


def test_settings_qdrant_local_vs_remote_modes() -> None:
    assert Settings(_env_file=None, qdrant_url="").is_qdrant_local is True
    assert Settings(_env_file=None, qdrant_url="local").is_qdrant_local is True
    assert Settings(_env_file=None, qdrant_url="LOCAL").is_qdrant_local is True
    assert Settings(_env_file=None, qdrant_url="http://localhost:6333").is_qdrant_local is False
    assert Settings(_env_file=None, qdrant_url="https://xyz.qdrant.io", qdrant_api_key="qkey").is_qdrant_local is False


async def test_local_embedded_qdrant_end_to_end(tmp_path: Path) -> None:
    qdrant_dir = tmp_path / "qdrant_data"
    cfg = Settings(
        _env_file=None,
        qdrant_url="local",
        qdrant_local_path=str(qdrant_dir),
        EMBEDDING_DIM=4,
    )

    try:
        # 1. Health check connects to local embedded disk storage
        ok, detail = await check_qdrant_health(cfg)
        assert ok is True
        assert "local" in detail
        assert qdrant_dir.is_dir()

        # 2. Repeated calls return shared singleton to avoid portalocker conflicts
        c1 = create_qdrant_client(cfg)
        c2 = create_qdrant_client(cfg)
        assert c1 is c2

        # close_qdrant_client keeps shared local client open for concurrent requests
        await close_qdrant_client(c1)

        # 3. Collection creation, upsert, reuse payload update, and RRF hybrid search work on disk
        await ensure_repolens_collection(c1, cfg)
        pid = "11111111-1111-1111-1111-111111111111"
        point = models.PointStruct(
            id=pid,
            vector={
                DENSE_VECTOR_NAME: [1.0, 0.0, 0.0, 0.0],
                SPARSE_VECTOR_NAME: models.SparseVector(indices=[10, 20], values=[1.5, 0.8]),
            },
            payload={
                "repo_key": "octocat/demo",
                "commit_sha": "sha1",
                "file_path": "src/auth.py",
                "symbol_name": "verify_token",
                "node_type": "function",
                "file_type": "code",
                "language": "python",
                "start_line": 1,
                "end_line": 5,
                "imports": ["jwt"],
                "content_hash": "hash1",
                "text": "def verify_token(): pass",
            },
        )
        await upsert_points_batch(c1, cfg.qdrant_collection_name, [point])
        existing = await fetch_existing_point_ids(c1, cfg.qdrant_collection_name, "octocat/demo")
        assert pid in existing

        await update_points_commit_sha(c1, cfg.qdrant_collection_name, [pid], "sha2")
        hits = await hybrid_search(
            client=c1,
            collection_name=cfg.qdrant_collection_name,
            repo_key="octocat/demo",
            commit_sha="sha2",
            dense_vector=[1.0, 0.0, 0.0, 0.0],
            sparse_vector=models.SparseVector(indices=[10], values=[1.0]),
            limit=5,
        )
        assert len(hits) == 1
        assert hits[0].file_path == "src/auth.py"
        assert hits[0].commit_sha == "sha2"
    finally:
        await close_all_local_qdrant_clients()


async def test_remote_qdrant_client_uses_url_and_api_key() -> None:
    cfg = Settings(
        _env_file=None,
        qdrant_url="https://example.qdrant.io:6333",
        qdrant_api_key="secret-qdrant-key",
    )
    with patch("backend.core.qdrant_client.AsyncQdrantClient") as mock_cls:
        create_qdrant_client(cfg)
    mock_cls.assert_called_once_with(
        url="https://example.qdrant.io:6333",
        api_key="secret-qdrant-key",
        timeout=10.0,
    )
