"""Bounded LRU disk cache for cloned repositories and path-traversal guards."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import time
from pathlib import Path
from typing import Callable, Dict, Optional
from urllib.parse import unquote


class PathTraversalError(ValueError):
    """Raised when a requested path escapes the repository root."""


def _handle_remove_readonly(func: Callable[[str], None], path: str, _exc_info: object) -> None:
    """Clear read-only bit on Windows before retrying removal (e.g., .git pack/idx files)."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def safe_rmtree(path: Path) -> None:
    """Remove a directory tree safely, handling Windows read-only files."""
    if not path.exists():
        return
    # Python 3.12+ deprecated onerror in favor of onexc; support both cleanly.
    try:
        shutil.rmtree(path, onexc=_handle_remove_readonly)
    except TypeError:
        shutil.rmtree(path, onerror=_handle_remove_readonly)


def safe_resolve_path(repo_dir: Path, relative_path: str) -> Path:
    """Resolve a relative path inside repo_dir, blocking traversal and symlink escapes."""
    decoded = unquote(relative_path or "")
    if (
        not relative_path
        or "\x00" in relative_path
        or "\x00" in decoded
        or relative_path.startswith(("/", "\\"))
        or decoded.startswith(("/", "\\"))
        or re.match(r"^[A-Za-z]:", relative_path)
        or re.match(r"^[A-Za-z]:", decoded)
    ):
        raise PathTraversalError("Path must be relative to the repository root.")

    if any(part == ".." for part in re.split(r"[/\\]+", decoded)):
        raise PathTraversalError(f"Path traversal is forbidden: {relative_path}")

    repo_root = repo_dir.resolve()
    candidate = (repo_root / relative_path).resolve()

    if candidate != repo_root and repo_root not in candidate.parents:
        raise PathTraversalError(f"Path escapes repository root: {relative_path}")

    # Reject symlinks anywhere along the relative path.
    current = repo_root
    for part in Path(relative_path).parts:
        current = current / part
        if current.is_symlink():
            raise PathTraversalError(f"Symlink access is forbidden: {relative_path}")

    return candidate


class RepoLRUCache:
    """Bounded LRU disk cache for cloned repositories (max_entries=15 by default)."""

    INDEX_FILENAME = ".lru_index.json"

    def __init__(self, base_dir: Path, max_entries: int = 15) -> None:
        self.base_dir = base_dir.resolve()
        self.max_entries = max(1, max_entries)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.base_dir / self.INDEX_FILENAME

    def _load_index(self) -> Dict[str, float]:
        if not self.index_path.exists():
            return {}
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): float(v) for k, v in data.items()}
        except (OSError, ValueError, TypeError):
            pass
        return {}

    def _save_index(self, index: Dict[str, float]) -> None:
        self.index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")

    @staticmethod
    def make_cache_key(owner: str, repo: str, commit_sha: str) -> str:
        """Build a filesystem-safe directory name for a repo+commit."""
        safe_owner = owner.replace("/", "_")
        safe_repo = repo.replace("/", "_")
        safe_sha = commit_sha[:12]
        return f"{safe_owner}__{safe_repo}__{safe_sha}"

    def get_repo_dir(self, owner: str, repo: str, commit_sha: str) -> Path:
        """Return the target directory path for a repo+commit."""
        return self.base_dir / self.make_cache_key(owner, repo, commit_sha)

    def touch(self, owner: str, repo: str, commit_sha: str) -> Path:
        """Mark a repo+commit as recently used and evict oldest entries if over capacity."""
        key = self.make_cache_key(owner, repo, commit_sha)
        index = self._load_index()
        index[key] = time.time()

        # Evict least-recently-used entries beyond max_entries.
        if len(index) > self.max_entries:
            sorted_keys = sorted(index.items(), key=lambda item: item[1])
            to_evict = len(index) - self.max_entries
            for old_key, _ in sorted_keys[:to_evict]:
                index.pop(old_key, None)
                safe_rmtree(self.base_dir / old_key)

        self._save_index(index)
        return self.base_dir / key

    def get_if_present(self, owner: str, repo: str, commit_sha: str) -> Optional[Path]:
        """Return cached repo directory if it exists on disk, updating LRU timestamp."""
        target = self.get_repo_dir(owner, repo, commit_sha)
        if target.is_dir():
            return self.touch(owner, repo, commit_sha)
        return None
