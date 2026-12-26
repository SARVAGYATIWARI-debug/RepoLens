"""Unit tests for Stage 5: Qdrant RRF hybrid retrieval and dependency graph extraction."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from qdrant_client import models

from backend.core.qdrant_client import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    build_search_filter,
    hybrid_search,
)
from backend.ingestion.graph_builder import (
    DependencyGraph,
    build_dependency_graph,
    dependency_graph_key,
    load_dependency_graph,
    save_dependency_graph,
)


def test_build_search_filter_strict_isolation_and_optional_filters() -> None:
    flt = build_search_filter("owner/repo", "sha1", file_filter="src/auth/jwt.py", language="Python")
    keys = {cond.key: cond.match.value for cond in flt.must}  # type: ignore[union-attr]
    assert keys == {
        "repo_key": "owner/repo",
        "commit_sha": "sha1",
        "language": "python",
        "file_path": "src/auth/jwt.py",
    }

    # Partial directory filter should not force exact MatchValue on file_path
    flt_partial = build_search_filter("owner/repo", "sha1", file_filter="src/auth/")
    partial_keys = {cond.key for cond in flt_partial.must}  # type: ignore[union-attr]
    assert partial_keys == {"repo_key", "commit_sha"}


async def test_hybrid_search_rrf_and_isolation() -> None:
    points = [
        SimpleNamespace(
            score=0.92,
            payload={
                "repo_key": "owner/repo",
                "commit_sha": "sha1",
                "file_path": "src/auth/jwt.py",
                "symbol_name": "verify_token",
                "node_type": "function",
                "file_type": "code",
                "language": "python",
                "start_line": 10,
                "end_line": 25,
                "imports": ["jwt"],
                "text": "def verify_token(): ...",
            },
        ),
        # Should be filtered out defensively if a foreign repo/commit leaked in mock
        SimpleNamespace(
            score=0.99,
            payload={
                "repo_key": "other/repo",
                "commit_sha": "sha1",
                "file_path": "src/auth/jwt.py",
                "symbol_name": "foreign",
                "node_type": "function",
                "file_type": "code",
                "language": "python",
                "start_line": 1,
                "end_line": 5,
                "imports": [],
                "text": "foreign",
            },
        ),
        # Should be filtered out by partial file_filter="src/auth"
        SimpleNamespace(
            score=0.80,
            payload={
                "repo_key": "owner/repo",
                "commit_sha": "sha1",
                "file_path": "src/db/models.py",
                "symbol_name": "User",
                "node_type": "class",
                "file_type": "code",
                "language": "python",
                "start_line": 1,
                "end_line": 15,
                "imports": [],
                "text": "class User: ...",
            },
        ),
    ]

    qdrant_client = AsyncMock()
    qdrant_client.query_points = AsyncMock(return_value=SimpleNamespace(points=points))

    hits = await hybrid_search(
        client=qdrant_client,
        collection_name="repolens_chunks",
        repo_key="owner/repo",
        commit_sha="sha1",
        dense_vector=[0.1, 0.2, 0.3],
        sparse_vector=models.SparseVector(indices=[1, 2], values=[0.5, 0.8]),
        limit=5,
        file_filter="src/auth",
        language="python",
    )

    qdrant_client.query_points.assert_awaited_once()
    kwargs = qdrant_client.query_points.call_args.kwargs
    assert kwargs["query"] == models.FusionQuery(fusion=models.Fusion.RRF)
    assert len(kwargs["prefetch"]) == 2
    assert kwargs["prefetch"][0].using == DENSE_VECTOR_NAME
    assert kwargs["prefetch"][1].using == SPARSE_VECTOR_NAME

    assert len(hits) == 1
    assert hits[0].symbol_name == "verify_token"
    assert hits[0].file_path == "src/auth/jwt.py"
    assert hits[0].start_line == 10
    assert hits[0].end_line == 25


def test_build_dependency_graph_python_and_js(tmp_path: Path) -> None:
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "config.py").write_text("SECRET = 'x'\n", encoding="utf-8")
    (tmp_path / "backend" / "auth.py").write_text(
        "from fastapi import Depends\nfrom .config import SECRET\n",
        encoding="utf-8",
    )
    (tmp_path / "backend" / "main.py").write_text(
        "from backend.auth import verify\nfrom backend.config import SECRET\n",
        encoding="utf-8",
    )
    (tmp_path / "frontend" / "src" / "api").mkdir(parents=True)
    (tmp_path / "frontend" / "src" / "api" / "client.js").write_text(
        "import axios from 'axios';\nexport const get = () => axios.get('/');\n",
        encoding="utf-8",
    )
    (tmp_path / "frontend" / "src" / "App.jsx").write_text(
        "import React from 'react';\nimport { get } from './api/client';\n",
        encoding="utf-8",
    )

    valid_files = [
        "backend/config.py",
        "backend/auth.py",
        "backend/main.py",
        "frontend/src/api/client.js",
        "frontend/src/App.jsx",
    ]
    graph = build_dependency_graph(tmp_path, valid_files)

    assert graph.forward["backend/main.py"] == ["backend/auth.py", "backend/config.py"]
    assert graph.forward["backend/auth.py"] == ["backend/config.py"]
    assert graph.forward["frontend/src/App.jsx"] == ["frontend/src/api/client.js"]

    # Reverse lookup: which files import backend/config.py?
    assert graph.get_dependents("backend/config.py") == ["backend/auth.py", "backend/main.py"]
    deps = graph.get_file_dependencies("backend/auth.py")
    assert deps["imports"] == ["backend/config.py"]
    assert deps["imported_by"] == ["backend/main.py"]
    assert deps["external_imports"] == ["fastapi"]


async def test_dependency_graph_redis_roundtrip() -> None:
    store: dict[str, tuple[str, int]] = {}
    redis_mock = AsyncMock()

    async def fake_set(key: str, value: str, ex: int) -> None:
        store[key] = (value, ex)

    async def fake_get(key: str) -> str | None:
        item = store.get(key)
        return item[0] if item else None

    redis_mock.set = AsyncMock(side_effect=fake_set)
    redis_mock.get = AsyncMock(side_effect=fake_get)

    graph = DependencyGraph(
        forward={"a.py": ["b.py"]},
        reverse={"b.py": ["a.py"]},
        external={"a.py": ["fastapi"]},
    )
    await save_dependency_graph(redis_mock, "owner/repo", "sha1", graph, ttl_seconds=604800)
    assert dependency_graph_key("owner/repo", "sha1") == "graph:owner/repo:sha1"
    assert store["graph:owner/repo:sha1"][1] == 604800

    loaded = await load_dependency_graph(redis_mock, "owner/repo", "sha1")
    assert loaded is not None
    assert loaded.forward == {"a.py": ["b.py"]}
    assert loaded.get_dependents("b.py") == ["a.py"]
    assert loaded.external == {"a.py": ["fastapi"]}
