"""Unit tests for Stage 2: GitHub URL validation, rate limiting, API check, LRU cache, filtering & redaction."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from backend.config import Settings
from backend.core.storage import PathTraversalError, RepoLRUCache, safe_resolve_path
from backend.ingestion.phase1_ingest import (
    RepoIngestionError,
    check_rate_limit,
    fetch_github_repo_metadata,
    filter_and_redact_repo,
    get_cached_repo_metadata,
    normalize_github_url,
    redact_secrets,
    set_cached_repo_metadata,
    shallow_clone_repo,
)


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("https://github.com/octocat/Hello-World", ("https://github.com/octocat/Hello-World", "octocat", "Hello-World")),
        ("https://www.github.com/octocat/Hello-World", ("https://github.com/octocat/Hello-World", "octocat", "Hello-World")),
        ("https://github.com/octocat/Hello-World/", ("https://github.com/octocat/Hello-World", "octocat", "Hello-World")),
        ("https://github.com/octocat/Hello-World.git", ("https://github.com/octocat/Hello-World", "octocat", "Hello-World")),
        (
            "https://github.com/octocat/Hello-World/tree/main/src",
            ("https://github.com/octocat/Hello-World", "octocat", "Hello-World"),
        ),
        (
            "https://github.com/octocat/Hello-World/blob/main/README.md",
            ("https://github.com/octocat/Hello-World", "octocat", "Hello-World"),
        ),
    ],
)
def test_normalize_github_url_valid(raw_url: str, expected: tuple[str, str, str]) -> None:
    assert normalize_github_url(raw_url) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://github.com/octocat/Hello-World",
        "https://gitlab.com/octocat/Hello-World",
        "https://127.0.0.1/octocat/Hello-World",
        "https://localhost/octocat/Hello-World",
        "https://user:pass@github.com/octocat/Hello-World",
        "https://github.com/octocat",
        "https://github.com/../Hello-World",
        "git@github.com:octocat/Hello-World.git",
    ],
)
def test_normalize_github_url_rejects_invalid_or_ssrf(bad_url: str) -> None:
    with pytest.raises(RepoIngestionError):
        normalize_github_url(bad_url)


async def test_check_rate_limit_enforces_hourly_cap() -> None:
    redis_mock = AsyncMock()
    redis_mock.incr = AsyncMock(side_effect=[1, 10, 11])
    redis_mock.expire = AsyncMock()

    await check_rate_limit(redis_mock, "1.2.3.4", limit=10, window_seconds=3600)
    redis_mock.expire.assert_awaited_once_with("ratelimit:1.2.3.4:ingest", 3600)

    await check_rate_limit(redis_mock, "1.2.3.4", limit=10, window_seconds=3600)

    with pytest.raises(RepoIngestionError) as exc_info:
        await check_rate_limit(redis_mock, "1.2.3.4", limit=10, window_seconds=3600)
    assert exc_info.value.status_code == 429


async def test_fetch_github_repo_metadata_success_and_token() -> None:
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        if request.url.path == "/repos/octocat/Hello-World":
            return httpx.Response(200, json={"private": False, "size": 512, "default_branch": "main"})
        if request.url.path == "/repos/octocat/Hello-World/commits/main":
            return httpx.Response(200, json={"sha": "abc123def456"})
        return httpx.Response(404)

    settings = Settings(_env_file=None, github_token="ghp_testtoken123")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        meta = await fetch_github_repo_metadata("octocat", "Hello-World", settings=settings, http_client=client)

    assert meta.repo_key == "octocat/Hello-World"
    assert meta.default_branch == "main"
    assert meta.latest_commit_sha == "abc123def456"
    assert meta.size_kb == 512
    assert seen_headers[0]["authorization"] == "Bearer ghp_testtoken123"


@pytest.mark.parametrize(
    ("status_code", "payload", "expected_status"),
    [
        (404, {}, 404),
        (403, {}, 403),
        (200, {"private": True, "size": 100, "default_branch": "main"}, 403),
        (200, {"private": False, "size": 0, "default_branch": "main"}, 400),
        (200, {"private": False, "size": 102401, "default_branch": "main"}, 400),
    ],
)
async def test_fetch_github_repo_metadata_rejections(
    status_code: int, payload: dict[str, object], expected_status: int
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=payload)

    settings = Settings(_env_file=None)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RepoIngestionError) as exc_info:
            await fetch_github_repo_metadata("octocat", "Bad-Repo", settings=settings, http_client=client)
    assert exc_info.value.status_code == expected_status


async def test_redis_repo_cache_roundtrip() -> None:
    store: dict[str, tuple[str, int]] = {}
    redis_mock = AsyncMock()

    async def fake_set(key: str, value: str, ex: int) -> None:
        store[key] = (value, ex)

    async def fake_get(key: str) -> str | None:
        item = store.get(key)
        return item[0] if item else None

    redis_mock.set = AsyncMock(side_effect=fake_set)
    redis_mock.get = AsyncMock(side_effect=fake_get)

    assert await get_cached_repo_metadata(redis_mock, "octocat", "Hello-World", "sha1") is None

    await set_cached_repo_metadata(
        redis_mock,
        "octocat",
        "Hello-World",
        "sha1",
        collection_name="repolens_chunks",
        file_tree=["src/app.py"],
        total_chunks=12,
        redacted_secrets_count=1,
        ttl_seconds=7 * 24 * 3600,
    )
    cached = await get_cached_repo_metadata(redis_mock, "octocat", "Hello-World", "sha1")
    assert cached is not None
    assert cached["total_chunks"] == 12
    assert cached["redacted_secrets_count"] == 1
    assert store["repo:octocat/Hello-World:sha:sha1"][1] == 7 * 24 * 3600


def test_lru_cache_eviction_and_path_traversal(tmp_path: Path) -> None:
    lru = RepoLRUCache(tmp_path, max_entries=2)
    for idx in range(3):
        repo_dir = lru.get_repo_dir("owner", f"repo{idx}", f"sha{idx}")
        repo_dir.mkdir(parents=True)
        (repo_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")
        lru.touch("owner", f"repo{idx}", f"sha{idx}")

    assert not lru.get_repo_dir("owner", "repo0", "sha0").exists()
    assert lru.get_repo_dir("owner", "repo1", "sha1").exists()
    assert lru.get_repo_dir("owner", "repo2", "sha2").exists()

    active_dir = lru.get_repo_dir("owner", "repo2", "sha2")
    resolved = safe_resolve_path(active_dir, "main.py")
    assert resolved == (active_dir / "main.py").resolve()

    with pytest.raises(PathTraversalError):
        safe_resolve_path(active_dir, "../repo1__sha1/main.py")
    with pytest.raises(PathTraversalError):
        safe_resolve_path(active_dir, "/etc/passwd")


def test_redact_secrets_patterns() -> None:
    sample = (
        'OPENAI_KEY = "sk-proj-1234567890abcdef123456"\n'
        'GOOGLE_KEY = "AIzaSyD1234567890abcdef1234567890"\n'
        'AWS_KEY = "AKIAIOSFODNN7EXAMPLE"\n'
        'DB = "postgres://admin:supersecret@db.internal:5432/app"\n'
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n"
    )
    redacted, count = redact_secrets(sample)
    assert count == 5
    assert "sk-proj-" not in redacted
    assert "AIzaSy" not in redacted
    assert "AKIAIOSFODNN7EXAMPLE" not in redacted
    assert "supersecret" not in redacted
    assert "MIIEowIBAAKCAQEA" not in redacted
    assert redacted.count("[REDACTED_SECRET]") == 5


def test_filter_and_redact_repo(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("ignored_dir/\n*.log\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text(
        'API_KEY = "sk-test1234567890abcdef"\nprint("ok")\n',
        encoding="utf-8",
    )
    (tmp_path / "src" / "bundle.min.js").write_text("var a=1;", encoding="utf-8")
    (tmp_path / "src" / "gen.py").write_text("# @generated\nx = 1\n", encoding="utf-8")
    (tmp_path / "src" / "bin.py").write_bytes(b"\x00\x01\x02binary")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("module.exports = {};", encoding="utf-8")
    (tmp_path / "ignored_dir").mkdir()
    (tmp_path / "ignored_dir" / "secret.py").write_text("x = 1", encoding="utf-8")
    (tmp_path / "package-lock.json").write_text(json.dumps({"lockfileVersion": 3}), encoding="utf-8")

    result = filter_and_redact_repo(tmp_path, Settings(_env_file=None))
    assert result.valid_files == ["src/app.py"]
    assert result.redacted_secrets_count == 1
    assert "[REDACTED_SECRET]" in (tmp_path / "src" / "app.py").read_text(encoding="utf-8")


def test_filter_and_redact_repo_empty_raises(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("unsupported extension", encoding="utf-8")
    with pytest.raises(RepoIngestionError, match="No supported source code files"):
        filter_and_redact_repo(tmp_path, Settings(_env_file=None))


def test_shallow_clone_repo_flags_and_errors(tmp_path: Path) -> None:
    target = tmp_path / "clone_target"

    with patch("backend.ingestion.phase1_ingest.subprocess.run") as mock_run:
        shallow_clone_repo("https://github.com/octocat/Hello-World", target, timeout_seconds=45)

    mock_run.assert_called_once()
    call_args, call_kwargs = mock_run.call_args
    assert call_args[0] == [
        "git",
        "-c",
        "http.version=HTTP/1.1",
        "-c",
        "http.postBuffer=524288000",
        "clone",
        "--depth",
        "1",
        "--",
        "https://github.com/octocat/Hello-World",
        str(target),
    ]
    assert call_kwargs["timeout"] == 45
    assert call_kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"

    # Transient HTTPS failure recovers on retry
    with (
        patch("backend.ingestion.phase1_ingest.time.sleep") as mock_sleep,
        patch(
            "backend.ingestion.phase1_ingest.subprocess.run",
            side_effect=[
                subprocess.CalledProcessError(
                    returncode=128,
                    cmd="git",
                    stderr="fatal: remote helper 'https' aborted session",
                ),
                None,
            ],
        ) as retry_run,
    ):
        shallow_clone_repo("https://github.com/octocat/Hello-World", target, timeout_seconds=45)
        assert retry_run.call_count == 2
        mock_sleep.assert_called_once_with(1.0)

    with (
        patch("backend.ingestion.phase1_ingest.time.sleep"),
        patch(
            "backend.ingestion.phase1_ingest.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="git", timeout=45),
        ),
    ):
        with pytest.raises(RepoIngestionError) as exc_info:
            shallow_clone_repo("https://github.com/octocat/Hello-World", target, timeout_seconds=45)
        assert exc_info.value.status_code == 504

    with (
        patch("backend.ingestion.phase1_ingest.time.sleep"),
        patch(
            "backend.ingestion.phase1_ingest.subprocess.run",
            side_effect=subprocess.CalledProcessError(returncode=128, cmd="git", stderr="fatal: repository not found"),
        ),
    ):
        with pytest.raises(RepoIngestionError) as exc_info:
            shallow_clone_repo("https://github.com/octocat/Hello-World", target, timeout_seconds=45)
        assert exc_info.value.status_code == 502
