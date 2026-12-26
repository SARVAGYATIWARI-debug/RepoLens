"""Stage 6: Five repository-scoped LangChain @tool functions with exception safety."""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import redis.asyncio as aioredis
from langchain_core.tools import BaseTool, tool
from qdrant_client import AsyncQdrantClient

from backend.config import Settings, get_settings
from backend.core.qdrant_client import hybrid_search as qdrant_hybrid_search
from backend.core.storage import PathTraversalError, safe_resolve_path
from backend.ingestion.graph_builder import DependencyGraph, load_dependency_graph
from backend.ingestion.phase2_index import DenseEmbedder, SparseBM25Embedder

MAX_READ_LINES = 250
MAX_REFERENCE_MATCHES = 50


@dataclass
class RepoToolContext:
    """Isolated runtime context scoping all agent tools to one repository commit."""

    repo_key: str
    commit_sha: str
    repo_dir: Path
    valid_files: Sequence[str]
    qdrant_client: Optional[AsyncQdrantClient] = None
    redis_client: Optional[aioredis.Redis] = None
    settings: Settings = field(default_factory=get_settings)
    dense_embedder: Optional[DenseEmbedder] = None
    sparse_embedder: Optional[SparseBM25Embedder] = None
    dependency_graph: Optional[DependencyGraph] = None

    @property
    def valid_file_set(self) -> Set[str]:
        return set(self.valid_files)


def format_file_tree(valid_files: Sequence[str], max_depth: int = 3) -> str:
    """Render an indented directory layout from valid_files up to max_depth."""
    depth_cap = max(1, min(int(max_depth), 10))
    tree: Dict[str, Any] = {}
    truncated_dirs: Set[str] = set()

    for rel_path in sorted(valid_files):
        parts = rel_path.split("/")
        node = tree
        if len(parts) <= depth_cap:
            for dir_part in parts[:-1]:
                node = node.setdefault(f"{dir_part}/", {})
            node[parts[-1]] = None
        else:
            for idx in range(depth_cap - 1):
                node = node.setdefault(f"{parts[idx]}/", {})
            cap_key = f"{parts[depth_cap - 1]}/"
            node.setdefault(cap_key, {})
            truncated_dirs.add("/".join(parts[:depth_cap]) + "/")

    lines: List[str] = []

    def _walk(subtree: Dict[str, Any], prefix_parts: List[str], depth: int) -> None:
        dirs = sorted(k for k in subtree if k.endswith("/"))
        files = sorted(k for k in subtree if not k.endswith("/"))
        indent = "  " * depth
        for d in dirs:
            full_dir = "/".join([*prefix_parts, d.rstrip("/")]) + "/"
            suffix = " (truncated)" if full_dir in truncated_dirs else ""
            lines.append(f"{indent}{d}{suffix}")
            _walk(subtree[d], [*prefix_parts, d.rstrip("/")], depth + 1)
        for f in files:
            lines.append(f"{indent}{f}")

    _walk(tree, [], 0)
    return "\n".join(lines) if lines else "(empty repository)"


def build_repo_tools(ctx: RepoToolContext) -> List[BaseTool]:
    """Create the 5 LangChain @tool functions bound to ctx (strictly scoped to active repo)."""

    @tool
    async def get_file_tree(repo_key: str, max_depth: int = 3) -> str:
        """Return the directory layout of the active repository up to max_depth."""
        try:
            if not repo_key or repo_key.strip() != ctx.repo_key:
                return (
                    f"Repository mismatch: active repository is '{ctx.repo_key}'. "
                    f"Call get_file_tree(repo_key='{ctx.repo_key}', max_depth={max_depth})."
                )
            tree_str = format_file_tree(ctx.valid_files, max_depth=max_depth)
            return f"Repository {ctx.repo_key} (commit {ctx.commit_sha[:7]}):\n{tree_str}"
        except Exception as exc:
            return f"Failed to build file tree: {exc}"

    @tool
    async def hybrid_search(
        query: str,
        file_filter: Optional[str] = None,
        language: Optional[str] = None,
    ) -> str:
        """Search indexed code and docs using Qdrant dense + sparse BM25 RRF hybrid retrieval."""
        try:
            if not query or not query.strip():
                return "Query cannot be empty. Provide keywords or a natural-language question."
            if ctx.qdrant_client is None:
                return "Hybrid search is unavailable because Qdrant client is not configured."

            d_embedder = ctx.dense_embedder or DenseEmbedder(ctx.settings)
            s_embedder = ctx.sparse_embedder or SparseBM25Embedder(ctx.settings.sparse_embedding_model)

            dense_vecs, sparse_vecs = await asyncio.gather(
                d_embedder.embed_batch([query.strip()]),
                s_embedder.embed_batch([query.strip()]),
            )
            hits = await qdrant_hybrid_search(
                client=ctx.qdrant_client,
                collection_name=ctx.settings.qdrant_collection_name,
                repo_key=ctx.repo_key,
                commit_sha=ctx.commit_sha,
                dense_vector=dense_vecs[0],
                sparse_vector=sparse_vecs[0],
                limit=8,
                file_filter=file_filter,
                language=language,
            )
            if not hits:
                return (
                    "No matching code chunks found for that query/filter. "
                    "Try broadening your query or calling get_file_tree()."
                )

            blocks: List[str] = []
            for idx, hit in enumerate(hits, start=1):
                blocks.append(
                    f"[{idx}] [[{hit.file_path}:{hit.start_line}-{hit.end_line}]] "
                    f"({hit.language} {hit.node_type} `{hit.symbol_name}`, score={hit.score:.4f})\n"
                    f"{hit.text}"
                )
            return "\n\n".join(blocks)
        except Exception as exc:
            return f"Hybrid search failed: {exc}. Try get_file_tree() or find_references()."

    @tool
    async def read_file_lines(file_path: str, start_line: int, end_line: int) -> str:
        """Read exact 1-based line numbers from a file in the active repository."""
        try:
            normalized = (file_path or "").strip().replace("\\", "/")
            if normalized.startswith("./"):
                normalized = normalized[2:]
            if not normalized:
                return "Invalid file_path. Call get_file_tree() first to find valid file paths."

            if normalized not in ctx.valid_file_set:
                return f"File not found in indexed repository: '{normalized}'. Call get_file_tree() first."

            resolved = safe_resolve_path(ctx.repo_dir, normalized)
            if not resolved.is_file():
                return f"File is missing on disk cache: '{normalized}'."

            start = max(1, int(start_line))
            end = int(end_line)
            if end < start:
                return f"Invalid line range {start_line}-{end_line}: end_line must be >= start_line."

            lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
            total_lines = len(lines)
            if total_lines == 0:
                return f"{normalized} is empty (0 lines)."
            if start > total_lines:
                return f"start_line {start} exceeds {normalized} line count ({total_lines} lines)."

            capped_end = min(end, start + MAX_READ_LINES - 1, total_lines)
            numbered = [f"{ln}: {lines[ln - 1]}" for ln in range(start, capped_end + 1)]
            trunc_note = " (truncated to 250 lines)" if capped_end < min(end, total_lines) else ""
            return (
                f"File: {normalized} (lines {start}-{capped_end} of {total_lines}){trunc_note}\n"
                + "\n".join(numbered)
            )
        except PathTraversalError as exc:
            return f"Access denied: {exc}"
        except Exception as exc:
            return f"Failed to read file '{file_path}': {exc}"

    @tool
    async def find_references(symbol: str) -> str:
        """Find exact occurrences of a symbol across indexed files in the active repository."""
        try:
            query = (symbol or "").strip()
            if len(query) < 2 or "\x00" in query:
                return "Symbol must be at least 2 non-null characters."

            matches: List[str] = []
            rg_bin = shutil.which("rg")

            if rg_bin:
                proc = await asyncio.to_thread(
                    subprocess.run,
                    [rg_bin, "-n", "--no-heading", "--color=never", "-F", "--", query, "."],
                    cwd=str(ctx.repo_dir),
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                valid_set = ctx.valid_file_set
                for raw_line in (proc.stdout or "").splitlines():
                    parts = raw_line.split(":", 2)
                    if len(parts) != 3:
                        continue
                    rel_path = parts[0].lstrip("./").replace("\\", "/")
                    if rel_path not in valid_set:
                        continue
                    matches.append(f"{rel_path}:{parts[1]}: {parts[2].strip()}")
                    if len(matches) >= MAX_REFERENCE_MATCHES:
                        break
            else:
                # Pure-Python regex fallback scoped strictly to valid_files
                pattern_str = rf"\b{re.escape(query)}\b" if re.match(r"^[A-Za-z0-9_]+$", query) else re.escape(query)
                regex = re.compile(pattern_str)
                for rel_path in sorted(ctx.valid_files):
                    try:
                        resolved = safe_resolve_path(ctx.repo_dir, rel_path)
                        if not resolved.is_file():
                            continue
                        content = resolved.read_text(encoding="utf-8", errors="replace")
                    except (OSError, PathTraversalError):
                        continue
                    for idx, line in enumerate(content.splitlines(), start=1):
                        if regex.search(line):
                            matches.append(f"{rel_path}:{idx}: {line.strip()}")
                            if len(matches) >= MAX_REFERENCE_MATCHES:
                                break
                    if len(matches) >= MAX_REFERENCE_MATCHES:
                        break

            if not matches:
                return f"No references found for '{query}' across indexed files."
            return f"References for '{query}' ({len(matches)} shown):\n" + "\n".join(matches)
        except Exception as exc:
            return f"Reference search failed for '{symbol}': {exc}"

    @tool
    async def get_dependency_graph(file_path: str) -> str:
        """Return outgoing imports and reverse-lookup dependents (imported_by) for file_path."""
        try:
            normalized = (file_path or "").strip().replace("\\", "/")
            if normalized.startswith("./"):
                normalized = normalized[2:]
            if not normalized:
                return "Invalid file_path. Call get_file_tree() first."
            safe_resolve_path(ctx.repo_dir, normalized)
            if normalized not in ctx.valid_file_set:
                return f"File not found in indexed repository: '{normalized}'. Call get_file_tree() first."

            graph = ctx.dependency_graph
            if graph is None and ctx.redis_client is not None:
                graph = await load_dependency_graph(ctx.redis_client, ctx.repo_key, ctx.commit_sha)
                ctx.dependency_graph = graph

            if graph is None:
                return "Dependency graph is not available for this repository."

            info = graph.get_file_dependencies(normalized)
            imports = info["imports"] or []
            imported_by = info["imported_by"] or []
            external = info["external_imports"] or []
            return (
                f"Dependency graph for {normalized}:\n"
                f"- Imports (internal files): {', '.join(imports) if imports else 'none'}\n"
                f"- Imported by (dependents): {', '.join(imported_by) if imported_by else 'none'}\n"
                f"- External imports: {', '.join(external) if external else 'none'}"
            )
        except PathTraversalError as exc:
            return f"Access denied: {exc}"
        except Exception as exc:
            return f"Failed to read dependency graph for '{file_path}': {exc}"

    return [
        get_file_tree,
        hybrid_search,
        read_file_lines,
        find_references,
        get_dependency_graph,
    ]
