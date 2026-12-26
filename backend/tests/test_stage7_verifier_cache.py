"""Unit tests for Stage 7: Deterministic citation verification and Redis QA caching."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import AsyncMock

from backend.agent.verifier import verify_citations
from backend.core.redis_client import (
    get_cached_qa_response,
    normalize_qa_query,
    qa_cache_key,
    set_cached_qa_response,
)


def _setup_repo(tmp_path: Path) -> tuple[Path, list[str]]:
    (tmp_path / "src" / "auth").mkdir(parents=True)
    (tmp_path / "src" / "auth" / "jwt.py").write_text(
        "line1\nline2\nline3\nline4\nline5\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("# Title\nBody\n", encoding="utf-8")
    # Unindexed secret file outside valid_files
    (tmp_path / "secret.env").write_text("SECRET=123\n", encoding="utf-8")
    return tmp_path, ["src/auth/jwt.py", "README.md"]


def test_verify_citations_valid_and_single_line(tmp_path: Path) -> None:
    repo_dir, valid_files = _setup_repo(tmp_path)
    answer = (
        "Token verification is in [[src/auth/jwt.py:2-4]] "
        "and documented at [[README.md:1]]."
    )
    result = verify_citations(answer, repo_dir, valid_files)

    assert result.cleaned_text == answer
    assert result.rejected_citations == []
    assert len(result.verified_citations) == 2
    assert result.verified_citations[0].to_dict() == {
        "raw_tag": "[[src/auth/jwt.py:2-4]]",
        "file_path": "src/auth/jwt.py",
        "start_line": 2,
        "end_line": 4,
    }
    assert result.verified_citations[1].to_dict() == {
        "raw_tag": "[[README.md:1]]",
        "file_path": "README.md",
        "start_line": 1,
        "end_line": 1,
    }


def test_verify_citations_rejects_out_of_range_and_reversed_lines(tmp_path: Path) -> None:
    repo_dir, valid_files = _setup_repo(tmp_path)
    answer = (
        "Valid [[src/auth/jwt.py:1-5]]. "
        "Too high [[src/auth/jwt.py:2-99]]. "
        "Zero start [[src/auth/jwt.py:0-2]]. "
        "Reversed [[src/auth/jwt.py:4-2]]."
    )
    result = verify_citations(answer, repo_dir, valid_files)

    assert len(result.verified_citations) == 1
    assert len(result.rejected_citations) == 3
    assert "[[src/auth/jwt.py:2-99]]" not in result.cleaned_text
    assert "[[src/auth/jwt.py:0-2]]" not in result.cleaned_text
    assert "[[src/auth/jwt.py:4-2]]" not in result.cleaned_text
    assert "[[src/auth/jwt.py:1-5]]" in result.cleaned_text


def test_verify_citations_rejects_missing_unindexed_and_traversal_paths(tmp_path: Path) -> None:
    repo_dir, valid_files = _setup_repo(tmp_path)
    answer = (
        "Missing [[src/nonexistent.py:1-3]], "
        "unindexed [[secret.env:1]], "
        "traversal [[../etc/passwd:1-2]], "
        "absolute [[/etc/passwd:1]], "
        "windows drive [[C:\\Windows\\win.ini:1]], "
        "kept [[README.md:1-2]]."
    )
    result = verify_citations(answer, repo_dir, valid_files)

    assert len(result.verified_citations) == 1
    assert result.verified_citations[0].file_path == "README.md"
    assert len(result.rejected_citations) == 5
    for bad in ("nonexistent.py", "secret.env", "../etc/passwd", "/etc/passwd", "win.ini"):
        assert bad not in result.cleaned_text


async def test_redis_qa_cache_hit_and_miss() -> None:
    store: dict[str, tuple[str, int]] = {}
    redis_mock = AsyncMock()

    async def fake_set(key: str, value: str, ex: int) -> None:
        store[key] = (value, ex)

    async def fake_get(key: str) -> str | None:
        item = store.get(key)
        return item[0] if item else None

    redis_mock.set = AsyncMock(side_effect=fake_set)
    redis_mock.get = AsyncMock(side_effect=fake_get)

    # Miss first
    assert await get_cached_qa_response(redis_mock, "owner/repo", "sha1", "Where is JWT?") is None

    # Save verified response
    await set_cached_qa_response(
        redis_client=redis_mock,
        repo_key="owner/repo",
        commit_sha="sha1",
        query="  Where   is JWT? ",
        answer="In [[src/auth/jwt.py:1-5]].",
        citations=[{"raw_tag": "[[src/auth/jwt.py:1-5]]", "file_path": "src/auth/jwt.py", "start_line": 1, "end_line": 5}],
        trace_steps=[{"step": "router", "detail": "Selected route: complex"}],
        ttl_seconds=3600,
    )

    expected_norm = normalize_qa_query("  Where   is JWT? ")
    assert expected_norm == "where is jwt?"
    expected_key = f"qa:owner/repo:sha1:{hashlib.sha256(expected_norm.encode('utf-8')).hexdigest()}"
    assert qa_cache_key("owner/repo", "sha1", "Where is JWT?") == expected_key
    assert store[expected_key][1] == 3600

    # Hit even with different casing/whitespace
    cached = await get_cached_qa_response(redis_mock, "owner/repo", "sha1", "where is   jwt?")
    assert cached is not None
    assert cached["answer"] == "In [[src/auth/jwt.py:1-5]]."
    assert len(cached["citations"]) == 1
    assert cached["citations"][0]["file_path"] == "src/auth/jwt.py"
