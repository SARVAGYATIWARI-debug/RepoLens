"""Stage 7: Deterministic post-generation citation verification and sanitization."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import unquote

from backend.core.storage import PathTraversalError, safe_resolve_path

# Matches [[relative/path/to/file.ext:start-end]] and single-line [[relative/path/to/file.ext:line]]
CITATION_TAG_RE = re.compile(r"\[\[([^\[\]\n]+?):(\d+)(?:-(\d+))?\]\]")


@dataclass(frozen=True)
class VerifiedCitation:
    """Validated inline citation metadata."""

    raw_tag: str
    file_path: str
    start_line: int
    end_line: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "raw_tag": self.raw_tag,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
        }


@dataclass(frozen=True)
class RejectedCitation:
    """Metadata describing why an invalid citation was stripped."""

    raw_tag: str
    file_path: str
    start_line: int
    end_line: int
    reason: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "raw_tag": self.raw_tag,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of post-generation citation validation."""

    cleaned_text: str
    verified_citations: List[VerifiedCitation] = field(default_factory=list)
    rejected_citations: List[RejectedCitation] = field(default_factory=list)


def _has_unsafe_path_syntax(raw_path: str) -> bool:
    if not raw_path or "\x00" in raw_path:
        return True
    decoded = unquote(raw_path)
    if "\x00" in decoded:
        return True
    for candidate in (raw_path, decoded):
        if candidate.startswith(("/", "\\")):
            return True
        if re.match(r"^[A-Za-z]:", candidate):
            return True
        parts = re.split(r"[/\\]+", candidate)
        if any(part in {"", ".", ".."} for part in parts):
            return True
    return False


def _get_line_count(
    repo_dir: Path,
    rel_path: str,
    valid_set: Set[str],
    cache: Dict[str, Optional[int]],
) -> Tuple[Optional[int], Optional[str]]:
    if rel_path in cache:
        count = cache[rel_path]
        return (count, None) if count is not None else (None, "file not found")

    if _has_unsafe_path_syntax(rel_path):
        cache[rel_path] = None
        return None, "path traversal or unsafe path syntax"

    if rel_path not in valid_set:
        cache[rel_path] = None
        return None, "file does not exist in indexed repository"

    try:
        resolved = safe_resolve_path(repo_dir, rel_path)
    except PathTraversalError as exc:
        cache[rel_path] = None
        return None, str(exc)

    if not resolved.is_file():
        cache[rel_path] = None
        return None, "file missing from local repository cache"

    try:
        total_lines = len(resolved.read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError as exc:
        cache[rel_path] = None
        return None, f"unreadable file: {exc}"

    cache[rel_path] = total_lines
    return total_lines, None


def verify_citations(
    text: str,
    repo_dir: Path,
    valid_files: Sequence[str],
) -> VerificationResult:
    """Validate all [[path:start-end]] / [[path:line]] citations against actual repo files.

    Invalid citations are stripped from cleaned_text and recorded in rejected_citations.
    """
    if not text:
        return VerificationResult(cleaned_text="")

    valid_set = set(valid_files)
    line_count_cache: Dict[str, Optional[int]] = {}
    verified: List[VerifiedCitation] = []
    rejected: List[RejectedCitation] = []
    seen_verified: Set[Tuple[str, int, int]] = set()

    def _replace_match(match: re.Match[str]) -> str:
        raw_tag = match.group(0)
        raw_path = match.group(1).strip()
        start_line = int(match.group(2))
        end_line = int(match.group(3)) if match.group(3) is not None else start_line

        normalized_path = raw_path.replace("\\", "/")
        total_lines, err_reason = _get_line_count(repo_dir, normalized_path, valid_set, line_count_cache)

        if err_reason is not None or total_lines is None:
            rejected.append(
                RejectedCitation(
                    raw_tag=raw_tag,
                    file_path=normalized_path,
                    start_line=start_line,
                    end_line=end_line,
                    reason=err_reason or "invalid file path",
                )
            )
            return ""

        if start_line < 1 or end_line < start_line or end_line > total_lines:
            rejected.append(
                RejectedCitation(
                    raw_tag=raw_tag,
                    file_path=normalized_path,
                    start_line=start_line,
                    end_line=end_line,
                    reason=f"line range {start_line}-{end_line} out of bounds (total lines: {total_lines})",
                )
            )
            return ""

        key = (normalized_path, start_line, end_line)
        if key not in seen_verified:
            seen_verified.add(key)
            verified.append(
                VerifiedCitation(
                    raw_tag=raw_tag,
                    file_path=normalized_path,
                    start_line=start_line,
                    end_line=end_line,
                )
            )
        return raw_tag

    cleaned = CITATION_TAG_RE.sub(_replace_match, text)
    # Tidy up spaces left behind by stripped tags without altering newlines
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:!?])", r"\1", cleaned)
    cleaned = cleaned.strip()

    return VerificationResult(
        cleaned_text=cleaned,
        verified_citations=verified,
        rejected_citations=rejected,
    )
