"""Unit tests for Stage 8: FastAPI endpoints (/ingest, /repos, /tree, /file, /chat) & SSE."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from backend.config import Settings
from backend.core.storage import RepoLRUCache
from backend.ingestion.phase1_ingest import RepoMetadata
from backend.ingestion.phase2_index import IndexingStats
from backend.main import app, format_sse
from backend.tests.test_stage6_agent import ScriptedMockChatModel


class FakeRedis:
    """In-memory async Redis stub supporting get/set/incr/expire/zadd/zrevrange/aclose."""

    def __init__(self) -> None:
        self.kv: Dict[str, str] = {}
        self.zsets: Dict[str, Dict[str, float]] = {}

    async def get(self, key: str) -> Optional[str]:
        return self.kv.get(key)

    async def set(self, key: str, value: str, ex: Optional[int] = None) -> bool:
        self.kv[key] = value
        return True

    async def incr(self, key: str) -> int:
        val = int(self.kv.get(key, "0")) + 1
        self.kv[key] = str(val)
        return val

    async def expire(self, key: str, seconds: int) -> bool:
        return True

    async def zadd(self, key: str, mapping: Dict[str, float]) -> int:
        bucket = self.zsets.setdefault(key, {})
        bucket.update(mapping)
        return len(mapping)

    async def zrevrange(self, key: str, start: int, end: int) -> List[str]:
        bucket = self.zsets.get(key, {})
        ordered = [k for k, _ in sorted(bucket.items(), key=lambda item: item[1], reverse=True)]
        return ordered[start : end + 1]

    async def aclose(self) -> None:
        return None


def _parse_sse_stream(raw_text: str) -> List[Tuple[str, Dict[str, Any]]]:
    events: List[Tuple[str, Dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        ev_data: Dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                ev_data = json.loads(line.split(":", 1)[1].strip())
        if ev_name:
            events.append((ev_name, ev_data))
    return events


def _seed_local_repo(cache_dir: Path, owner: str = "octocat", repo: str = "demo", sha: str = "abc12345") -> Path:
    lru = RepoLRUCache(cache_dir, max_entries=15)
    repo_dir = lru.get_repo_dir(owner, repo, sha)
    (repo_dir / "src").mkdir(parents=True, exist_ok=True)
    (repo_dir / "README.md").write_text("# Demo\nOverview line\n", encoding="utf-8")
    (repo_dir / "src" / "app.py").write_text(
        "def run():\n    return 'ok'\n",
        encoding="utf-8",
    )
    (repo_dir / ".env").write_text("SECRET=should_never_be_exposed\n", encoding="utf-8")
    lru.touch(owner, repo, sha)
    return repo_dir


def test_format_sse_structure() -> None:
    frame = format_sse("validating", {"message": "ok"})
    assert frame == 'event: validating\ndata: {"message": "ok"}\n\n'


def test_ingest_cache_miss_then_cache_hit_and_error(tmp_path: Path) -> None:
    fake_redis = FakeRedis()
    fake_qdrant = AsyncMock()
    cfg = Settings(_env_file=None, local_repo_cache_dir=str(tmp_path / "cache"))
    meta = RepoMetadata(
        owner="octocat",
        repo="demo",
        canonical_url="https://github.com/octocat/demo",
        default_branch="main",
        latest_commit_sha="abc12345",
        size_kb=42,
    )

    def fake_clone(_url: str, target_dir: Path, timeout_seconds: int = 45) -> Path:
        (target_dir / "src").mkdir(parents=True, exist_ok=True)
        (target_dir / "src" / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")
        return target_dir

    client = TestClient(app)

    with (
        patch("backend.main.get_settings", return_value=cfg),
        patch("backend.main.create_redis_client", return_value=fake_redis),
        patch("backend.main.create_qdrant_client", return_value=fake_qdrant),
        patch("backend.main.fetch_github_repo_metadata", new=AsyncMock(return_value=meta)),
        patch("backend.main.shallow_clone_repo", side_effect=fake_clone),
        patch(
            "backend.main.index_chunks_to_qdrant",
            new=AsyncMock(return_value=IndexingStats(total_chunks=1, embedded_chunks=1, reused_chunks=0, batches_processed=1)),
        ),
    ):
        # 1. Cache miss full pipeline
        resp1 = client.post("/ingest", json={"repo_url": "https://github.com/octocat/demo"})
        assert resp1.status_code == 200
        assert resp1.headers["content-type"].startswith("text/event-stream")
        events1 = _parse_sse_stream(resp1.text)
        names1 = [name for name, _ in events1]
        assert names1 == [
            "validating",
            "cache_miss",
            "cloning",
            "filtering",
            "redacting",
            "parsing",
            "embedding",
            "indexing",
            "done",
        ]
        assert events1[-1][1]["cached"] is False
        assert events1[-1][1]["file_tree"] == ["src/app.py"]

        # 2. Second ingest of unchanged SHA -> Cache hit
        resp2 = client.post("/ingest", json={"repo_url": "https://github.com/octocat/demo"})
        events2 = _parse_sse_stream(resp2.text)
        assert [name for name, _ in events2] == ["validating", "cache_hit", "done"]
        assert events2[-1][1]["cached"] is True

        # 3. Invalid URL -> SSE error event
        resp3 = client.post("/ingest", json={"repo_url": "http://localhost/bad/repo"})
        events3 = _parse_sse_stream(resp3.text)
        assert events3[-1][0] == "error"
        assert events3[-1][1]["status_code"] == 400


def test_repos_tree_and_file_endpoints_with_traversal_protection(tmp_path: Path) -> None:
    fake_redis = FakeRedis()
    cache_dir = tmp_path / "cache"
    cfg = Settings(_env_file=None, local_repo_cache_dir=str(cache_dir))
    _seed_local_repo(cache_dir)

    fake_redis.kv["repo:octocat/demo:sha:abc12345"] = json.dumps(
        {
            "qdrant_collection_name": "repolens_chunks",
            "file_tree": ["README.md", "src/app.py"],
            "total_chunks": 2,
            "redacted_secrets_count": 0,
            "ingested_at": "2026-12-24T00:00:00Z",
        }
    )
    fake_redis.zsets["repolens:recent_repos"] = {"octocat/demo@abc12345": 1000.0}

    client = TestClient(app)
    with (
        patch("backend.main.get_settings", return_value=cfg),
        patch("backend.main.create_redis_client", return_value=fake_redis),
    ):
        # GET /repos
        repos_resp = client.get("/repos")
        assert repos_resp.status_code == 200
        assert repos_resp.json()["repos"][0]["repo_key"] == "octocat/demo"
        assert repos_resp.json()["repos"][0]["total_files"] == 2

        # GET /tree
        tree_resp = client.get("/tree", params={"repo_key": "octocat/demo", "commit_sha": "abc12345"})
        assert tree_resp.status_code == 200
        tree_data = tree_resp.json()
        assert tree_data["total_files"] == 2
        assert tree_data["tree"][0]["name"] == "src"
        assert tree_data["tree"][0]["type"] == "dir"
        assert tree_data["tree"][1]["name"] == "README.md"

        # GET /file (valid)
        file_resp = client.get(
            "/file",
            params={"repo_key": "octocat/demo", "commit_sha": "abc12345", "path": "src/app.py"},
        )
        assert file_resp.status_code == 200
        assert file_resp.json()["total_lines"] == 2
        assert file_resp.json()["language"] == "python"
        assert "def run():" in file_resp.json()["content"]

        # GET /file (path traversal -> 400)
        trav_resp = client.get(
            "/file",
            params={"repo_key": "octocat/demo", "commit_sha": "abc12345", "path": "../.env"},
        )
        assert trav_resp.status_code == 400

        # GET /file (unindexed file -> 404)
        unindexed_resp = client.get(
            "/file",
            params={"repo_key": "octocat/demo", "commit_sha": "abc12345", "path": ".env"},
        )
        assert unindexed_resp.status_code == 404


def test_chat_sse_stream_citation_verification_and_qa_cache(tmp_path: Path) -> None:
    fake_redis = FakeRedis()
    fake_qdrant = AsyncMock()
    cache_dir = tmp_path / "cache"
    cfg = Settings(_env_file=None, local_repo_cache_dir=str(cache_dir))
    _seed_local_repo(cache_dir)

    fake_redis.kv["repo:octocat/demo:sha:abc12345"] = json.dumps(
        {
            "qdrant_collection_name": "repolens_chunks",
            "file_tree": ["README.md", "src/app.py"],
            "total_chunks": 2,
            "redacted_secrets_count": 0,
            "ingested_at": "2026-12-24T00:00:00Z",
        }
    )

    mock_llm = ScriptedMockChatModel(
        responses=[
            AIMessage(
                content="Entrypoint is [[src/app.py:1-2]]. Fake claim [[src/missing.py:1-9]]."
            )
        ]
    )

    client = TestClient(app)
    with (
        patch("backend.main.get_settings", return_value=cfg),
        patch("backend.main.create_redis_client", return_value=fake_redis),
        patch("backend.main.create_qdrant_client", return_value=fake_qdrant),
        patch("backend.agent.graph.create_chat_model", return_value=mock_llm),
    ):
        # 1. QA Cache miss -> runs LangGraph + verify_citations + caches answer
        resp1 = client.post(
            "/chat",
            json={
                "repo_key": "octocat/demo",
                "commit_sha": "abc12345",
                "query": "Give me an overview of this repo",
                "thread_id": "thread-1",
            },
        )
        assert resp1.status_code == 200
        events1 = _parse_sse_stream(resp1.text)
        ev_names1 = [name for name, _ in events1]
        assert "trace" in ev_names1
        assert ev_names1.count("token") == 1
        assert "citations" in ev_names1
        assert ev_names1[-1] == "done"

        citations_ev = next(data for name, data in events1 if name == "citations")
        assert len(citations_ev["citations"]) == 1
        assert citations_ev["citations"][0]["file_path"] == "src/app.py"
        assert len(citations_ev["rejected"]) == 1
        assert citations_ev["rejected"][0]["file_path"] == "src/missing.py"
        assert "src/missing.py" not in citations_ev["cleaned_answer"]

        done_ev1 = events1[-1][1]
        assert done_ev1["cached"] is False

        # 2. QA Cache hit on repeated query
        resp2 = client.post(
            "/chat",
            json={
                "repo_key": "octocat/demo",
                "commit_sha": "abc12345",
                "query": "  give me an overview of this repo  ",
                "thread_id": "thread-1",
            },
        )
        assert resp2.status_code == 200
        events2 = _parse_sse_stream(resp2.text)
        assert [name for name, _ in events2] == ["trace", "token", "citations", "done"]
        assert events2[0][1]["step"] == "qa_cache"
        assert events2[-1][1]["cached"] is True
        assert len(events2[2][1]["citations"]) == 1


def test_chat_hinglish_followup_preserves_qa_cached_mermaid_context(tmp_path: Path) -> None:
    """Turn 1 QA cache hit (Mermaid diagram) must hydrate into Turn 2 Hinglish follow-up."""
    from backend.core.redis_client import qa_cache_key

    fake_redis = FakeRedis()
    fake_qdrant = AsyncMock()
    cache_dir = tmp_path / "cache"
    cfg = Settings(_env_file=None, local_repo_cache_dir=str(cache_dir))
    _seed_local_repo(cache_dir)

    fake_redis.kv["repo:octocat/demo:sha:abc12345"] = json.dumps(
        {
            "qdrant_collection_name": "repolens_chunks",
            "file_tree": ["README.md", "src/app.py"],
            "total_chunks": 2,
            "redacted_secrets_count": 0,
            "ingested_at": "2026-12-24T00:00:00Z",
        }
    )
    cached_diagram_answer = "```mermaid\ngraph TD\n  App-->Run\n```\nEntry in [[src/app.py:1-2]]."
    fake_redis.kv[qa_cache_key("octocat/demo", "abc12345", "Generate architecture diagram")] = json.dumps(
        {
            "answer": cached_diagram_answer,
            "citations": [{"raw_tag": "[[src/app.py:1-2]]", "file_path": "src/app.py", "start_line": 1, "end_line": 2}],
            "trace_steps": [],
        }
    )

    mock_llm = ScriptedMockChatModel(
        seen_messages=[],
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc_read",
                        "name": "read_file_lines",
                        "args": {"file_path": "src/app.py", "start_line": 1, "end_line": 2},
                    }
                ],
            ),
            AIMessage(content="`run()` returns `'ok'` directly in [[src/app.py:1-2]]."),
        ],
    )

    client = TestClient(app)
    with (
        patch("backend.main.get_settings", return_value=cfg),
        patch("backend.main.create_redis_client", return_value=fake_redis),
        patch("backend.main.create_qdrant_client", return_value=fake_qdrant),
        patch("backend.agent.graph.create_chat_model", return_value=mock_llm),
    ):
        # Turn 1: hits QA cache
        resp1 = client.post(
            "/chat",
            json={
                "repo_key": "octocat/demo",
                "commit_sha": "abc12345",
                "query": "Generate architecture diagram",
                "thread_id": "thread-hinglish-e2e",
            },
        )
        assert resp1.status_code == 200
        events1 = _parse_sse_stream(resp1.text)
        assert events1[-1][1]["cached"] is True

        # Turn 2: Hinglish follow-up on same thread_id must receive Turn 1 Mermaid context and invoke tools
        resp2 = client.post(
            "/chat",
            json={
                "repo_key": "octocat/demo",
                "commit_sha": "abc12345",
                "query": "Esa kaise ho sakta hai",
                "thread_id": "thread-hinglish-e2e",
            },
        )
        assert resp2.status_code == 200
        events2 = _parse_sse_stream(resp2.text)
        assert any(name == "trace" and data.get("step") == "tool:read_file_lines" for name, data in events2)
        assert events2[-1][1]["cached"] is False
        cit_ev = next(data for name, data in events2 if name == "citations")
        assert len(cit_ev["citations"]) == 1
        assert cit_ev["citations"][0]["file_path"] == "src/app.py"

        seen_prompt = "\n".join(str(m.content) for m in mock_llm.seen_messages[0])
        assert "graph TD" in seen_prompt
        assert "Esa kaise ho sakta hai" in seen_prompt
