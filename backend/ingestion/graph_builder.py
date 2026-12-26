"""Stage 5: Lightweight import/dependency graph extraction and Redis persistence."""

from __future__ import annotations

import json
import posixpath
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import redis.asyncio as aioredis
import tree_sitter

from backend.ingestion.phase2_index import (
    EXTENSION_TO_LANGUAGE,
    _extract_imports,
    get_ts_language,
)

JS_TS_EXTENSIONS = (".js", ".jsx", ".ts", ".tsx")


@dataclass
class DependencyGraph:
    """Bidirectional file-level dependency graph for a repository commit."""

    forward: Dict[str, List[str]] = field(default_factory=dict)
    reverse: Dict[str, List[str]] = field(default_factory=dict)
    external: Dict[str, List[str]] = field(default_factory=dict)

    def get_file_dependencies(self, file_path: str) -> Dict[str, object]:
        """Return outgoing imports, reverse-lookup imported_by dependents, and external imports."""
        normalized = file_path.strip().replace("\\", "/")
        if normalized.startswith("./"):
            normalized = normalized[2:]
        return {
            "file": normalized,
            "imports": list(self.forward.get(normalized, [])),
            "imported_by": list(self.reverse.get(normalized, [])),
            "external_imports": list(self.external.get(normalized, [])),
        }

    def get_dependents(self, file_path: str) -> List[str]:
        """Reverse-lookup helper: return all files that import file_path."""
        normalized = file_path.strip().replace("\\", "/")
        if normalized.startswith("./"):
            normalized = normalized[2:]
        return list(self.reverse.get(normalized, []))

    def to_json(self) -> str:
        """Serialize dependency graph to JSON string."""
        return json.dumps(
            {
                "forward": self.forward,
                "reverse": self.reverse,
                "external": self.external,
            }
        )

    @classmethod
    def from_json(cls, raw: str) -> "DependencyGraph":
        """Deserialize dependency graph from JSON string."""
        data = json.loads(raw)
        return cls(
            forward={str(k): list(v) for k, v in (data.get("forward") or {}).items()},
            reverse={str(k): list(v) for k, v in (data.get("reverse") or {}).items()},
            external={str(k): list(v) for k, v in (data.get("external") or {}).items()},
        )


def dependency_graph_key(repo_key: str, commit_sha: str) -> str:
    """Return Redis key for storing a repository's dependency graph."""
    return f"graph:{repo_key}:{commit_sha}"


def _resolve_python_import(
    source_file: str,
    imp: str,
    valid_set: Set[str],
) -> Optional[str]:
    """Resolve a Python import string to an internal repository file if present."""
    if imp.startswith("."):
        dots = len(imp) - len(imp.lstrip("."))
        remainder = imp.lstrip(".")
        base_dir = posixpath.dirname(source_file)
        for _ in range(dots - 1):
            base_dir = posixpath.dirname(base_dir)
        rel_mod = remainder.replace(".", "/")
        candidate_base = posixpath.normpath(posixpath.join(base_dir, rel_mod)) if rel_mod else base_dir
        for candidate in (f"{candidate_base}.py", f"{candidate_base}/__init__.py"):
            cleaned = candidate.lstrip("./")
            if cleaned in valid_set and cleaned != source_file:
                return cleaned
        return None

    mod_path = imp.replace(".", "/")
    candidates = [f"{mod_path}.py", f"{mod_path}/__init__.py"]
    # Also try stripping top-level package if repository root is the package itself
    if "/" in mod_path:
        sub_path = mod_path.split("/", 1)[1]
        candidates.extend([f"{sub_path}.py", f"{sub_path}/__init__.py"])

    for candidate in candidates:
        if candidate in valid_set and candidate != source_file:
            return candidate

    # Fallback suffix match (e.g. repo placed under src/ or app/)
    suffix_py = f"/{mod_path}.py"
    suffix_init = f"/{mod_path}/__init__.py"
    for vf in sorted(valid_set):
        if vf != source_file and (vf.endswith(suffix_py) or vf.endswith(suffix_init)):
            return vf
    return None


def _resolve_js_ts_import(
    source_file: str,
    imp: str,
    valid_set: Set[str],
) -> Optional[str]:
    """Resolve a JS/TS/TSX import string to an internal repository file if present."""
    candidates_base: List[str] = []
    if imp.startswith("."):
        base_dir = posixpath.dirname(source_file)
        joined = posixpath.normpath(posixpath.join(base_dir, imp))
        candidates_base.append(joined.lstrip("./"))
    elif imp.startswith("@/"):
        sub = imp[2:]
        candidates_base.extend([sub, f"src/{sub}"])
    else:
        return None

    for base in candidates_base:
        if base in valid_set and base != source_file:
            return base
        for ext in JS_TS_EXTENSIONS:
            cand = f"{base}{ext}"
            if cand in valid_set and cand != source_file:
                return cand
        for ext in JS_TS_EXTENSIONS:
            cand = f"{base}/index{ext}"
            if cand in valid_set and cand != source_file:
                return cand
    return None


def _resolve_other_import(
    source_file: str,
    imp: str,
    language: str,
    valid_set: Set[str],
) -> Optional[str]:
    """Resolve C/C++, Java, or Go internal repository imports."""
    if language == "cpp":
        base_dir = posixpath.dirname(source_file)
        rel_cand = posixpath.normpath(posixpath.join(base_dir, imp)).lstrip("./")
        if rel_cand in valid_set and rel_cand != source_file:
            return rel_cand
        suffix = f"/{imp}"
        for vf in sorted(valid_set):
            if vf != source_file and (vf == imp or vf.endswith(suffix)):
                return vf
    elif language == "java":
        java_path = imp.replace(".", "/") + ".java"
        for vf in sorted(valid_set):
            if vf != source_file and (vf == java_path or vf.endswith(f"/{java_path}")):
                return vf
    elif language == "go":
        # Match package directory suffix in repo (e.g. github.com/org/repo/internal/auth -> internal/auth/*.go)
        parts = [p for p in imp.split("/") if p]
        for idx in range(len(parts)):
            sub_dir = "/".join(parts[idx:])
            matches = sorted(
                vf for vf in valid_set
                if vf != source_file and vf.endswith(".go") and (vf.startswith(f"{sub_dir}/") or f"/{sub_dir}/" in vf)
            )
            if matches:
                return matches[0]
    return None


def resolve_import_target(
    source_file: str,
    imp: str,
    language: str,
    valid_set: Set[str],
) -> Optional[str]:
    """Resolve an import string to a file inside valid_set, or None if external."""
    if language == "python":
        return _resolve_python_import(source_file, imp, valid_set)
    if language in {"javascript", "typescript", "tsx"}:
        return _resolve_js_ts_import(source_file, imp, valid_set)
    if language in {"cpp", "java", "go"}:
        return _resolve_other_import(source_file, imp, language, valid_set)
    return None


def build_dependency_graph(repo_dir: Path, valid_files: Sequence[str]) -> DependencyGraph:
    """Parse repository source files with Tree-sitter and build forward & reverse dependency lists."""
    valid_set = set(valid_files)
    forward: Dict[str, Set[str]] = {}
    reverse: Dict[str, Set[str]] = {}
    external: Dict[str, Set[str]] = {}

    for rel_path in sorted(valid_files):
        file_path = repo_dir / rel_path
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        language = EXTENSION_TO_LANGUAGE.get(ext)
        if not language:
            continue

        content = file_path.read_text(encoding="utf-8", errors="replace")
        source_bytes = content.encode("utf-8", errors="replace")
        parser = tree_sitter.Parser(get_ts_language(language))
        tree = parser.parse(source_bytes)
        raw_imports = _extract_imports(tree.root_node, source_bytes, language)

        for imp in raw_imports:
            target = resolve_import_target(rel_path, imp, language, valid_set)
            if target:
                forward.setdefault(rel_path, set()).add(target)
                reverse.setdefault(target, set()).add(rel_path)
            else:
                external.setdefault(rel_path, set()).add(imp)

    return DependencyGraph(
        forward={k: sorted(v) for k, v in sorted(forward.items())},
        reverse={k: sorted(v) for k, v in sorted(reverse.items())},
        external={k: sorted(v) for k, v in sorted(external.items())},
    )


async def save_dependency_graph(
    redis_client: aioredis.Redis,
    repo_key: str,
    commit_sha: str,
    graph: DependencyGraph,
    ttl_seconds: int = 7 * 24 * 3600,
) -> None:
    """Persist dependency graph JSON in Redis under graph:{repo_key}:{commit_sha}."""
    await redis_client.set(
        dependency_graph_key(repo_key, commit_sha),
        graph.to_json(),
        ex=ttl_seconds,
    )


async def load_dependency_graph(
    redis_client: aioredis.Redis,
    repo_key: str,
    commit_sha: str,
) -> Optional[DependencyGraph]:
    """Load dependency graph from Redis if present."""
    raw = await redis_client.get(dependency_graph_key(repo_key, commit_sha))
    if not raw:
        return None
    try:
        return DependencyGraph.from_json(raw)
    except (ValueError, TypeError):
        return None
