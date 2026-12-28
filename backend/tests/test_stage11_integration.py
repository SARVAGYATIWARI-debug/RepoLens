"""Stage 11: End-to-end backend integration and security regression tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from backend.agent.tools import RepoToolContext, build_repo_tools
from backend.agent.verifier import verify_citations
from backend.config import Settings
from backend.core.storage import PathTraversalError, safe_resolve_path
from backend.ingestion.phase1_ingest import RepoIngestionError, RepoMetadata, normalize_github_url
from backend.ingestion.phase2_index import IndexingStats
from backend.main import _build_cors_origins, app
from backend.tests.test_stage6_agent import ScriptedMockChatModel
from backend.tests.test_stage8_api import FakeRedis, _parse_sse_stream


def test_end_to_end_pipeline_ingest_browse_chat_and_cache(tmp_path: Path) -> None:
    """Verify full backend flow: POST /ingest -> GET /repos -> GET /tree -> GET /file -> POST /chat -> cache hits."""
    fake_redis = FakeRedis()
    fake_qdrant = AsyncMock()
    cfg = Settings(_env_file=None, local_repo_cache_dir=str(tmp_path / "cache"))
    meta = RepoMetadata(
        owner="octocat",
        repo="e2e-repo",
        canonical_url="https://github.com/octocat/e2e-repo",
        default_branch="main",
        latest_commit_sha="feedface1234",
        size_kb=128,
    )

    def fake_clone(_url: str, target_dir: Path, timeout_seconds: int = 45) -> Path:
        (target_dir / "src" / "auth").mkdir(parents=True, exist_ok=True)
        (target_dir / "src" / "api").mkdir(parents=True, exist_ok=True)
        (target_dir / "README.md").write_text("# E2E Repo\nSample service.\n", encoding="utf-8")
        (target_dir / "src" / "auth" / "jwt.py").write_text(
            'API_KEY = "sk-proj-1234567890abcdef1234"\n'
            "def verify_token(token: str) -> bool:\n"
            "    return bool(token)\n",
            encoding="utf-8",
        )
        (target_dir / "src" / "api" / "routes.py").write_text(
            "from src.auth.jwt import verify_token\n"
            "def login(tok: str) -> bool:\n"
            "    return verify_token(tok)\n",
            encoding="utf-8",
        )
        return target_dir

    mock_llm = ScriptedMockChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc_dep",
                        "name": "get_dependency_graph",
                        "args": {"file_path": "src/auth/jwt.py"},
                    }
                ],
            ),
            AIMessage(
                content=(
                    "Token verification is defined in [[src/auth/jwt.py:2-3]] "
                    "and imported by [[src/api/routes.py:1-3]]. "
                    "Invalid hallucination [[src/auth/fake.py:1-9]]."
                )
            ),
        ]
    )

    client = TestClient(app)
    with (
        patch("backend.main.get_settings", return_value=cfg),
        patch("backend.main.create_redis_client", return_value=fake_redis),
        patch("backend.main.create_qdrant_client", return_value=fake_qdrant),
        patch("backend.main.fetch_github_repo_metadata", new=AsyncMock(return_value=meta)),
        patch("backend.main.shallow_clone_repo", side_effect=fake_clone),
        patch(
            "backend.main.index_chunks_to_qdrant",
            new=AsyncMock(return_value=IndexingStats(total_chunks=3, embedded_chunks=3, reused_chunks=0, batches_processed=1)),
        ),
        patch("backend.agent.graph.create_chat_model", return_value=mock_llm),
    ):
        # 1. POST /ingest SSE (cache miss -> full parse + redact + index)
        ingest_resp = client.post("/ingest", json={"repo_url": "https://github.com/octocat/e2e-repo"})
        assert ingest_resp.status_code == 200
        ingest_events = _parse_sse_stream(ingest_resp.text)
        assert ingest_events[-1][0] == "done"
        assert ingest_events[-1][1]["redacted_secrets_count"] == 1
        assert ingest_events[-1][1]["cached"] is False

        # 2. GET /repos
        repos_resp = client.get("/repos")
        assert repos_resp.status_code == 200
        repos = repos_resp.json()["repos"]
        assert len(repos) == 1
        assert repos[0]["repo_key"] == "octocat/e2e-repo"

        # 3. GET /tree
        tree_resp = client.get("/tree", params={"repo_key": "octocat/e2e-repo", "commit_sha": "feedface1234"})
        assert tree_resp.status_code == 200
        assert tree_resp.json()["total_files"] == 3

        # 4. GET /file verifies secret redaction occurred before serving/indexing
        file_resp = client.get(
            "/file",
            params={"repo_key": "octocat/e2e-repo", "commit_sha": "feedface1234", "path": "src/auth/jwt.py"},
        )
        assert file_resp.status_code == 200
        assert "[REDACTED_SECRET]" in file_resp.json()["content"]
        assert "sk-proj-" not in file_resp.json()["content"]

        # 5. POST /chat SSE (real LangGraph + tool call + deterministic citation verification)
        chat_resp = client.post(
            "/chat",
            json={
                "repo_key": "octocat/e2e-repo",
                "commit_sha": "feedface1234",
                "query": "Where is token verification implemented and which files depend on it?",
                "thread_id": "e2e-thread",
            },
        )
        assert chat_resp.status_code == 200
        chat_events = _parse_sse_stream(chat_resp.text)
        assert any(name == "trace" and data.get("step") == "tool:get_dependency_graph" for name, data in chat_events)
        cit_ev = next(data for name, data in chat_events if name == "citations")
        assert len(cit_ev["citations"]) == 2
        assert len(cit_ev["rejected"]) == 1
        assert "src/auth/fake.py" not in cit_ev["cleaned_answer"]
        assert chat_events[-1][0] == "done"
        assert chat_events[-1][1]["cached"] is False

        # 6. Repeat POST /chat -> Redis QA cache hit
        chat_resp_2 = client.post(
            "/chat",
            json={
                "repo_key": "octocat/e2e-repo",
                "commit_sha": "feedface1234",
                "query": "where is token verification implemented and which files depend on it?",
                "thread_id": "e2e-thread",
            },
        )
        chat_events_2 = _parse_sse_stream(chat_resp_2.text)
        assert [name for name, _ in chat_events_2] == ["trace", "token", "citations", "done"]
        assert chat_events_2[-1][1]["cached"] is True

        # 7. Repeat POST /ingest -> Redis repo cache hit
        ingest_resp_2 = client.post("/ingest", json={"repo_url": "https://github.com/octocat/e2e-repo"})
        ingest_events_2 = _parse_sse_stream(ingest_resp_2.text)
        assert [name for name, _ in ingest_events_2] == ["validating", "cache_hit", "done"]
        assert ingest_events_2[-1][1]["cached"] is True


@pytest.mark.parametrize(
    "bad_path",
    [
        "../.env",
        "%2e%2e%2f.env",
        "%2e%2e/.env",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "src/../../secret.txt",
    ],
)
def test_security_path_traversal_blocked_across_api_tools_and_verifier(tmp_path: Path, bad_path: str) -> None:
    (tmp_path / "app.py").write_text("print('ok')\n", encoding="utf-8")

    # 1. safe_resolve_path
    with pytest.raises(PathTraversalError):
        safe_resolve_path(tmp_path, bad_path)

    # 2. read_file_lines tool
    ctx = RepoToolContext(
        repo_key="octocat/sec",
        commit_sha="abcd1234",
        repo_dir=tmp_path,
        valid_files=["app.py"],
        settings=Settings(_env_file=None),
    )
    tools = {t.name: t for t in build_repo_tools(ctx)}
    # Invoke synchronously via asyncio.run inside helper or direct coroutine
    import asyncio

    tool_out = asyncio.run(tools["read_file_lines"].ainvoke({"file_path": bad_path, "start_line": 1, "end_line": 1}))
    assert "not found" in tool_out.lower() or "access denied" in tool_out.lower()

    # 3. verify_citations strips encoded/Windows/traversal tags
    ver = verify_citations(f"Bad [[{bad_path}:1]] and good [[app.py:1]].", tmp_path, ["app.py"])
    assert len(ver.verified_citations) == 1
    assert len(ver.rejected_citations) == 1
    assert bad_path not in ver.cleaned_text

    # 4. GET /file returns 400 for traversal syntax
    fake_redis = FakeRedis()
    import json

    fake_redis.kv["repo:octocat/sec:sha:abcd1234"] = json.dumps(
        {"qdrant_collection_name": "repolens_chunks", "file_tree": ["app.py"], "total_chunks": 1}
    )
    cfg = Settings(_env_file=None, local_repo_cache_dir=str(tmp_path))
    client = TestClient(app)
    with (
        patch("backend.main.get_settings", return_value=cfg),
        patch("backend.main.create_redis_client", return_value=fake_redis),
    ):
        resp = client.get("/file", params={"repo_key": "octocat/sec", "commit_sha": "abcd1234", "path": bad_path})
    assert resp.status_code == 400


@pytest.mark.parametrize(
    "ssrf_url",
    [
        "file:///etc/passwd",
        "http://github.com/octocat/Hello-World",
        "https://169.254.169.254/latest/meta-data",
        "https://evil.com/octocat/Hello-World",
        "https://user:pass@github.com/octocat/Hello-World",
    ],
)
def test_security_ssrf_and_non_github_urls_blocked(ssrf_url: str) -> None:
    with pytest.raises(RepoIngestionError):
        normalize_github_url(ssrf_url)


def test_security_cors_defaults_not_wildcard() -> None:
    cfg = Settings(_env_file=None)
    assert "*" not in cfg.cors_origins_list
    assert "http://localhost:5173" in cfg.cors_origins_list


def test_cors_allows_vercel_preview_regex_and_strips_trailing_slashes() -> None:
    merged = _build_cors_origins(
        ["https://repolens-frontend-alpha.vercel.app/", "https://custom.example.com/"]
    )
    assert merged == [
        "https://repolens-frontend-alpha.vercel.app",
        "http://localhost:5173",
        "https://custom.example.com",
    ]

    client = TestClient(app)
    for allowed_origin in (
        "https://repolens-frontend-alpha.vercel.app",
        "https://repolens-frontend-git-preview-123.vercel.app",
        "http://localhost:5173",
    ):
        resp = client.options(
            "/health",
            headers={
                "Origin": allowed_origin,
                "Access-Control-Request-Method": "POST",
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == allowed_origin
        assert resp.headers.get("access-control-allow-credentials") == "true"

    blocked = client.options(
        "/health",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in blocked.headers
