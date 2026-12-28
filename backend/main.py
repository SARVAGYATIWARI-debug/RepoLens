"""FastAPI entry point for RepoLens: health, ingestion SSE, repo browsing, and chat SSE."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Literal, Optional
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field

from backend.agent.graph import build_repolens_graph
from backend.agent.tools import RepoToolContext
from backend.agent.verifier import verify_citations
from backend.config import Settings, get_settings
from backend.core.qdrant_client import (
    check_qdrant_health,
    close_all_local_qdrant_clients,
    close_qdrant_client,
    create_qdrant_client,
)
from backend.core.redis_client import (
    append_thread_turn,
    check_redis_health,
    create_redis_client,
    get_cached_qa_response,
    get_thread_history,
    normalize_qa_query,
    set_cached_qa_response,
)
from backend.core.storage import PathTraversalError, RepoLRUCache, safe_resolve_path
from backend.ingestion.graph_builder import build_dependency_graph, save_dependency_graph
from backend.ingestion.phase1_ingest import (
    RepoIngestionError,
    check_rate_limit,
    fetch_github_repo_metadata,
    filter_and_redact_repo,
    get_cached_repo_metadata,
    normalize_github_url,
    set_cached_repo_metadata,
    shallow_clone_repo,
)
from backend.ingestion.phase2_index import chunk_repository_files, index_chunks_to_qdrant

RECENT_REPOS_ZSET = "repolens:recent_repos"

LANGUAGE_BY_EXT: Dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "cpp",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".md": "markdown",
    ".json": "json",
    ".sql": "sql",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".html": "html",
    ".css": "css",
}


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    application.state.checkpointer = MemorySaver()
    try:
        yield
    finally:
        await close_all_local_qdrant_clients()


settings = get_settings()

DEFAULT_CORS_ORIGINS = (
    "https://repolens-frontend-alpha.vercel.app",
    "http://localhost:5173",
)


def _build_cors_origins(configured_origins: List[str]) -> List[str]:
    """Merge CORS_ORIGINS (stripped of trailing slashes) with required Vercel/local origins."""
    merged: List[str] = []
    seen = set()
    for raw in [*DEFAULT_CORS_ORIGINS, *configured_origins]:
        cleaned = (raw or "").strip().rstrip("/")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            merged.append(cleaned)
    return merged


app = FastAPI(
    title="RepoLens API",
    description="Agentic codebase intelligence platform with AST-aware hybrid RAG and verified citations.",
    version="0.2.0",
    lifespan=lifespan,
)
app.state.checkpointer = MemorySaver()

app.add_middleware(
    CORSMiddleware,
    allow_origins=_build_cors_origins(settings.cors_origins_list),
    allow_origin_regex=r"https://repolens-frontend.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Request / Response Models
# ---------------------------------------------------------------------------


class DependencyStatus(BaseModel):
    ok: bool
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    redis: DependencyStatus
    qdrant: DependencyStatus


class IngestRequest(BaseModel):
    repo_url: str = Field(..., min_length=1, description="Public GitHub repository URL")


class RepoSummary(BaseModel):
    repo_key: str
    commit_sha: str
    total_files: int
    total_chunks: int
    redacted_secrets_count: int
    ingested_at: str


class ReposResponse(BaseModel):
    repos: List[RepoSummary]


class TreeNode(BaseModel):
    name: str
    path: str
    type: Literal["dir", "file"]
    children: Optional[List["TreeNode"]] = None


TreeNode.model_rebuild()


class TreeResponse(BaseModel):
    repo_key: str
    commit_sha: str
    total_files: int
    tree: List[TreeNode]


class FileContentResponse(BaseModel):
    repo_key: str
    commit_sha: str
    path: str
    content: str
    total_lines: int
    language: str


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    repo_key: str = Field(..., min_length=3)
    commit_sha: str = Field(..., min_length=4)
    query: str = Field(..., min_length=1)
    thread_id: Optional[str] = None
    history: Optional[List[ChatHistoryItem]] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def format_sse(event: str, data: Dict[str, Any]) -> str:
    """Format a Server-Sent Events frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _parse_repo_key(repo_key: str) -> tuple[str, str]:
    cleaned = (repo_key or "").strip()
    parts = cleaned.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1] or any(p in {".", ".."} for p in parts):
        raise HTTPException(status_code=400, detail="Invalid repo_key. Expected '<owner>/<repo>'.")
    return parts[0], parts[1]


def _normalize_rel_path(raw_path: str) -> str:
    cleaned = (raw_path or "").strip().replace("\\", "/")
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _build_nested_tree(file_paths: List[str]) -> List[TreeNode]:
    """Convert flat list of relative file paths into a sorted nested TreeNode structure."""
    root: Dict[str, Any] = {}
    for rel_path in sorted(file_paths):
        parts = rel_path.split("/")
        cursor = root
        for d in parts[:-1]:
            cursor = cursor.setdefault(f"{d}/", {})
        cursor[parts[-1]] = None

    def _to_nodes(subtree: Dict[str, Any], prefix: str = "") -> List[TreeNode]:
        dirs = sorted(k for k in subtree if k.endswith("/"))
        files = sorted(k for k in subtree if not k.endswith("/"))
        nodes: List[TreeNode] = []
        for d in dirs:
            name = d[:-1]
            node_path = f"{prefix}/{name}" if prefix else name
            nodes.append(TreeNode(name=name, path=node_path, type="dir", children=_to_nodes(subtree[d], node_path)))
        for f in files:
            node_path = f"{prefix}/{f}" if prefix else f
            nodes.append(TreeNode(name=f, path=node_path, type="file"))
        return nodes

    return _to_nodes(root)


async def _record_recent_repo(redis_client: Any, repo_key: str, commit_sha: str) -> None:
    member = f"{repo_key}@{commit_sha}"
    await redis_client.zadd(RECENT_REPOS_ZSET, {member: time.time()})


async def _ensure_local_repo_dir(
    owner: str,
    repo: str,
    commit_sha: str,
    cfg: Settings,
) -> Path:
    """Return local LRU repo directory, re-cloning and filtering if disk cache was evicted."""
    lru = RepoLRUCache(cfg.resolved_repo_cache_dir, max_entries=cfg.max_cached_repos)
    existing = lru.get_if_present(owner, repo, commit_sha)
    if existing is not None:
        return existing

    target_dir = lru.get_repo_dir(owner, repo, commit_sha)
    canonical_url = f"https://github.com/{owner}/{repo}"
    await asyncio.to_thread(shallow_clone_repo, canonical_url, target_dir, cfg.clone_timeout_seconds)
    lru.touch(owner, repo, commit_sha)
    await asyncio.to_thread(filter_and_redact_repo, target_dir, cfg)
    return target_dir


def _extract_chunk_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return ""


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Check FastAPI, Redis, and Qdrant connectivity",
)
async def health_check() -> JSONResponse:
    """Verify connectivity to Redis and Qdrant and return service health."""
    cfg = get_settings()
    (redis_ok, redis_detail), (qdrant_ok, qdrant_detail) = await asyncio.gather(
        check_redis_health(cfg),
        check_qdrant_health(cfg),
    )

    all_ok = redis_ok and qdrant_ok
    payload = HealthResponse(
        status="ok" if all_ok else "degraded",
        service="repolens-backend",
        redis=DependencyStatus(ok=redis_ok, detail=redis_detail),
        qdrant=DependencyStatus(ok=qdrant_ok, detail=qdrant_detail),
    )
    http_status = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_status, content=payload.model_dump())


@app.post("/ingest", summary="Validate, clone, parse, and index a GitHub repository (SSE)")
async def ingest_repository(payload: IngestRequest, request: Request) -> StreamingResponse:
    """Stream Phase 1 + Phase 2 ingestion progress via Server-Sent Events."""
    cfg = get_settings()
    client_ip = request.client.host if request.client else "unknown"

    async def event_stream() -> AsyncGenerator[str, None]:
        redis_client = create_redis_client(cfg)
        qdrant_client = create_qdrant_client(cfg)
        try:
            yield format_sse("validating", {"message": "Validating GitHub repository URL and metadata..."})
            canonical_url, owner, repo = normalize_github_url(payload.repo_url)

            await check_rate_limit(
                redis_client,
                client_ip,
                limit=cfg.ingest_rate_limit_per_hour,
            )
            meta = await fetch_github_repo_metadata(owner, repo, settings=cfg)

            if await request.is_disconnected():
                return

            cached = await get_cached_repo_metadata(redis_client, owner, repo, meta.latest_commit_sha)
            if cached is not None:
                await _record_recent_repo(redis_client, meta.repo_key, meta.latest_commit_sha)
                yield format_sse(
                    "cache_hit",
                    {
                        "repo_key": meta.repo_key,
                        "commit_sha": meta.latest_commit_sha,
                        "cached": True,
                        **cached,
                    },
                )
                yield format_sse(
                    "done",
                    {
                        "repo_key": meta.repo_key,
                        "commit_sha": meta.latest_commit_sha,
                        "file_tree": cached.get("file_tree", []),
                        "total_chunks": cached.get("total_chunks", 0),
                        "redacted_secrets_count": cached.get("redacted_secrets_count", 0),
                        "cached": True,
                    },
                )
                return

            yield format_sse(
                "cache_miss",
                {"repo_key": meta.repo_key, "commit_sha": meta.latest_commit_sha},
            )

            if await request.is_disconnected():
                return

            yield format_sse("cloning", {"message": f"Shallow cloning {meta.repo_key}..."})
            lru = RepoLRUCache(cfg.resolved_repo_cache_dir, max_entries=cfg.max_cached_repos)
            target_dir = lru.get_repo_dir(meta.owner, meta.repo, meta.latest_commit_sha)
            await asyncio.to_thread(
                shallow_clone_repo,
                canonical_url,
                target_dir,
                cfg.clone_timeout_seconds,
            )
            lru.touch(meta.owner, meta.repo, meta.latest_commit_sha)

            if await request.is_disconnected():
                return

            yield format_sse("filtering", {"message": "Filtering files and checking .gitignore rules..."})
            filter_result = await asyncio.to_thread(filter_and_redact_repo, target_dir, cfg)

            yield format_sse(
                "redacting",
                {
                    "message": f"Scanned {len(filter_result.valid_files)} files for secrets.",
                    "redacted_secrets_count": filter_result.redacted_secrets_count,
                    "valid_files_count": len(filter_result.valid_files),
                },
            )

            if await request.is_disconnected():
                return

            yield format_sse("parsing", {"message": "Parsing AST chunks and dependency graph..."})
            chunks = await asyncio.to_thread(
                chunk_repository_files,
                target_dir,
                filter_result.valid_files,
                meta.repo_key,
                meta.latest_commit_sha,
                cfg,
            )
            dep_graph = await asyncio.to_thread(build_dependency_graph, target_dir, filter_result.valid_files)

            if await request.is_disconnected():
                return

            yield format_sse("embedding", {"message": f"Generating dense + sparse embeddings for {len(chunks)} chunks..."})
            yield format_sse("indexing", {"message": "Upserting hybrid vectors into Qdrant..."})

            progress_queue: asyncio.Queue[Optional[tuple[str, Dict[str, Any]]]] = asyncio.Queue()

            async def _on_index_progress(ev_name: str, ev_data: Dict[str, Any]) -> None:
                await progress_queue.put((ev_name, ev_data))

            async def _run_indexing():
                try:
                    return await index_chunks_to_qdrant(
                        qdrant_client=qdrant_client,
                        chunks=chunks,
                        repo_key=meta.repo_key,
                        commit_sha=meta.latest_commit_sha,
                        settings=cfg,
                        on_progress=_on_index_progress,
                    )
                finally:
                    await progress_queue.put(None)

            index_task = asyncio.create_task(_run_indexing())
            while True:
                item = await progress_queue.get()
                if item is None:
                    break
                if await request.is_disconnected():
                    index_task.cancel()
                    return
                ev_name, ev_data = item
                yield format_sse(ev_name, ev_data)

            stats = await index_task

            await save_dependency_graph(
                redis_client,
                meta.repo_key,
                meta.latest_commit_sha,
                dep_graph,
                ttl_seconds=cfg.repo_cache_ttl_seconds,
            )
            await set_cached_repo_metadata(
                redis_client=redis_client,
                owner=meta.owner,
                repo=meta.repo,
                commit_sha=meta.latest_commit_sha,
                collection_name=cfg.qdrant_collection_name,
                file_tree=filter_result.valid_files,
                total_chunks=stats.total_chunks,
                redacted_secrets_count=filter_result.redacted_secrets_count,
                ttl_seconds=cfg.repo_cache_ttl_seconds,
            )
            await _record_recent_repo(redis_client, meta.repo_key, meta.latest_commit_sha)

            yield format_sse(
                "done",
                {
                    "repo_key": meta.repo_key,
                    "commit_sha": meta.latest_commit_sha,
                    "file_tree": filter_result.valid_files,
                    "total_chunks": stats.total_chunks,
                    "embedded_chunks": stats.embedded_chunks,
                    "reused_chunks": stats.reused_chunks,
                    "redacted_secrets_count": filter_result.redacted_secrets_count,
                    "cached": False,
                },
            )
        except RepoIngestionError as exc:
            yield format_sse("error", {"message": exc.message, "status_code": exc.status_code})
        except Exception as exc:
            yield format_sse("error", {"message": f"Ingestion failed: {exc}", "status_code": 500})
        finally:
            await redis_client.aclose()
            await close_qdrant_client(qdrant_client)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/repos", response_model=ReposResponse, summary="List recently indexed/cached repositories")
async def list_repositories() -> ReposResponse:
    """Return recently ingested repositories from Redis for quick switcher."""
    cfg = get_settings()
    redis_client = create_redis_client(cfg)
    try:
        members = await redis_client.zrevrange(RECENT_REPOS_ZSET, 0, 19)
        repos: List[RepoSummary] = []
        for member in members:
            if "@" not in member:
                continue
            repo_key, commit_sha = member.split("@", 1)
            if "/" not in repo_key:
                continue
            owner, repo = repo_key.split("/", 1)
            cached = await get_cached_repo_metadata(redis_client, owner, repo, commit_sha)
            if not cached:
                continue
            file_tree = cached.get("file_tree") or []
            repos.append(
                RepoSummary(
                    repo_key=repo_key,
                    commit_sha=commit_sha,
                    total_files=len(file_tree) if isinstance(file_tree, list) else 0,
                    total_chunks=int(cached.get("total_chunks") or 0),
                    redacted_secrets_count=int(cached.get("redacted_secrets_count") or 0),
                    ingested_at=str(cached.get("ingested_at") or ""),
                )
            )
        return ReposResponse(repos=repos)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Unable to load repositories: {exc}") from exc
    finally:
        await redis_client.aclose()


@app.get("/tree", response_model=TreeResponse, summary="Return nested repository file tree")
async def get_repository_tree(
    repo_key: str = Query(..., min_length=3),
    commit_sha: str = Query(..., min_length=4),
) -> TreeResponse:
    """Return nested file tree JSON for an indexed repository commit."""
    owner, repo = _parse_repo_key(repo_key)
    cfg = get_settings()
    redis_client = create_redis_client(cfg)
    try:
        cached = await get_cached_repo_metadata(redis_client, owner, repo, commit_sha)
    finally:
        await redis_client.aclose()

    if not cached:
        raise HTTPException(status_code=404, detail="Indexed repository/commit not found.")

    file_tree = list(cached.get("file_tree") or [])
    return TreeResponse(
        repo_key=f"{owner}/{repo}",
        commit_sha=commit_sha,
        total_files=len(file_tree),
        tree=_build_nested_tree(file_tree),
    )


@app.get("/file", response_model=FileContentResponse, summary="Read an indexed file safely")
async def get_repository_file(
    repo_key: str = Query(..., min_length=3),
    commit_sha: str = Query(..., min_length=4),
    path: str = Query(..., min_length=1),
) -> FileContentResponse:
    """Return raw file content + line count, strictly protected against path traversal."""
    owner, repo = _parse_repo_key(repo_key)
    normalized_path = _normalize_rel_path(path)
    if not normalized_path:
        raise HTTPException(status_code=400, detail="File path is required.")

    cfg = get_settings()
    redis_client = create_redis_client(cfg)
    try:
        cached = await get_cached_repo_metadata(redis_client, owner, repo, commit_sha)
    finally:
        await redis_client.aclose()

    if not cached:
        raise HTTPException(status_code=404, detail="Indexed repository/commit not found.")

    valid_files = set(cached.get("file_tree") or [])
    decoded_path = unquote(normalized_path).replace("\\", "/")
    if (
        "\x00" in normalized_path
        or "\x00" in decoded_path
        or ".." in normalized_path.split("/")
        or ".." in decoded_path.split("/")
        or normalized_path.startswith(("/", "\\"))
        or decoded_path.startswith(("/", "\\"))
        or re.match(r"^[A-Za-z]:", normalized_path)
        or re.match(r"^[A-Za-z]:", decoded_path)
    ):
        raise HTTPException(status_code=400, detail="Invalid file path: path traversal is forbidden.")
    if normalized_path not in valid_files:
        raise HTTPException(status_code=404, detail=f"File '{normalized_path}' not found in indexed repository.")

    try:
        repo_dir = await _ensure_local_repo_dir(owner, repo, commit_sha, cfg)
        resolved = safe_resolve_path(repo_dir, normalized_path)
    except PathTraversalError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RepoIngestionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    if not resolved.is_file():
        raise HTTPException(status_code=404, detail=f"File '{normalized_path}' is missing on disk.")

    content = resolved.read_text(encoding="utf-8", errors="replace")
    total_lines = len(content.splitlines())
    language = LANGUAGE_BY_EXT.get(resolved.suffix.lower(), "plaintext")
    return FileContentResponse(
        repo_key=f"{owner}/{repo}",
        commit_sha=commit_sha,
        path=normalized_path,
        content=content,
        total_lines=total_lines,
        language=language,
    )


@app.post("/chat", summary="Ask a question about an indexed repository (SSE)")
async def chat_with_repository(payload: ChatRequest, request: Request) -> StreamingResponse:
    """Stream agent thinking trace, answer tokens, and verified citations via SSE."""
    owner, repo = _parse_repo_key(payload.repo_key)
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    cfg = get_settings()
    redis_client = create_redis_client(cfg)
    try:
        cached_repo = await get_cached_repo_metadata(redis_client, owner, repo, payload.commit_sha)
    except Exception:
        await redis_client.aclose()
        raise

    if not cached_repo:
        await redis_client.aclose()
        raise HTTPException(status_code=404, detail="Indexed repository/commit not found. Ingest it first.")

    valid_files = list(cached_repo.get("file_tree") or [])
    thread_id = payload.thread_id or f"{owner}/{repo}:{payload.commit_sha}:{uuid.uuid4().hex[:8]}"

    async def event_stream() -> AsyncGenerator[str, None]:
        qdrant_client = create_qdrant_client(cfg)
        repo_key = f"{owner}/{repo}"
        try:
            redis_history = await get_thread_history(redis_client, repo_key, payload.commit_sha, thread_id)
            payload_history = [
                {"role": item.role, "content": item.content.strip()}
                for item in (payload.history or [])
                if item.content and item.content.strip()
            ]
            prior_history = redis_history if redis_history else payload_history
            prev_human = next(
                (item["content"] for item in reversed(prior_history) if item["role"] == "user"),
                None,
            )
            is_identical_repeat = (
                prev_human is not None and normalize_qa_query(query) == normalize_qa_query(prev_human)
            )
            allow_global_qa_cache = (not prior_history) or is_identical_repeat

            # 1. Redis QA Cache check (standalone turns or identical repeats only; never hijack follow-ups)
            cached_qa = (
                await get_cached_qa_response(
                    redis_client,
                    repo_key,
                    payload.commit_sha,
                    query,
                )
                if allow_global_qa_cache
                else None
            )
            if cached_qa is not None:
                yield format_sse("trace", {"step": "qa_cache", "detail": "QA cache hit"})
                answer_text = str(cached_qa.get("answer") or "")
                if answer_text and not is_identical_repeat:
                    await append_thread_turn(
                        redis_client,
                        repo_key,
                        payload.commit_sha,
                        thread_id,
                        query,
                        answer_text,
                        ttl_seconds=cfg.qa_cache_ttl_seconds,
                    )
                if answer_text:
                    yield format_sse("token", {"content": answer_text})
                yield format_sse(
                    "citations",
                    {
                        "citations": cached_qa.get("citations") or [],
                        "rejected": [],
                        "cleaned_answer": answer_text,
                    },
                )
                yield format_sse("done", {"cached": True, "thread_id": thread_id})
                return

            # 2. Ensure local repository directory is available
            repo_dir = await _ensure_local_repo_dir(owner, repo, payload.commit_sha, cfg)
            ctx = RepoToolContext(
                repo_key=repo_key,
                commit_sha=payload.commit_sha,
                repo_dir=repo_dir,
                valid_files=valid_files,
                qdrant_client=qdrant_client,
                redis_client=redis_client,
                settings=cfg,
            )
            graph = build_repolens_graph(ctx, checkpointer=app.state.checkpointer)
            run_config = {"configurable": {"thread_id": thread_id}}

            existing_state = await graph.aget_state(run_config)
            existing_msgs = (
                list((existing_state.values or {}).get("messages") or [])
                if existing_state and existing_state.values
                else []
            )
            existing_turn_msgs = sum(
                1
                for msg in existing_msgs
                if isinstance(msg, HumanMessage)
                or (isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None))
            )
            missing_history = (
                prior_history[existing_turn_msgs:] if len(prior_history) > existing_turn_msgs else []
            )
            hydrated_messages = [
                HumanMessage(content=item["content"])
                if item["role"] == "user"
                else AIMessage(content=item["content"])
                for item in missing_history
            ]

            inputs = {
                "messages": [*hydrated_messages, HumanMessage(content=query)],
                "repo_key": repo_key,
                "commit_sha": payload.commit_sha,
                "iterations": 0,
                "citations": [],
                "trace_steps": [],
            }

            streamed_tokens: List[str] = []
            final_raw_answer = ""
            collected_trace: List[Dict[str, Any]] = []

            async for event in graph.astream_events(inputs, config=run_config, version="v2"):
                if await request.is_disconnected():
                    return

                ev_type = event.get("event", "")
                ev_name = event.get("name", "")
                ev_data = event.get("data") or {}

                if ev_type == "on_chain_start" and ev_name in {"router", "fast_overview", "agent", "tools"}:
                    step_info = {"step": ev_name, "detail": f"Running {ev_name}"}
                    collected_trace.append(step_info)
                    yield format_sse("trace", step_info)

                elif ev_type == "on_tool_start":
                    step_info = {"step": f"tool:{ev_name}", "detail": f"Calling {ev_name}"}
                    collected_trace.append(step_info)
                    yield format_sse("trace", step_info)

                elif ev_type == "on_tool_end":
                    output_str = str(ev_data.get("output") or "")
                    step_info = {"step": f"tool:{ev_name}:done", "detail": f"Returned {len(output_str)} chars"}
                    collected_trace.append(step_info)
                    yield format_sse("trace", step_info)

                elif ev_type == "on_custom_event" and ev_name == "llm_retry":
                    streamed_tokens.clear()
                    attempt = ev_data.get("attempt", 1)
                    max_retries = ev_data.get("max_retries", cfg.llm_max_retries)
                    delay_s = float(ev_data.get("delay_seconds", cfg.llm_retry_base_delay_seconds))
                    delay_label = int(delay_s) if delay_s.is_integer() else delay_s
                    step_info = {
                        "step": "llm_retry",
                        "detail": (
                            f"Temporary Gemini spike — retrying in {delay_label}s "
                            f"(attempt {attempt}/{max_retries})..."
                        ),
                    }
                    collected_trace.append(step_info)
                    yield format_sse("trace", step_info)

                elif ev_type == "on_chat_model_stream":
                    chunk = ev_data.get("chunk")
                    if chunk is not None and not getattr(chunk, "tool_call_chunks", None):
                        token_text = _extract_chunk_text(getattr(chunk, "content", ""))
                        if token_text:
                            streamed_tokens.append(token_text)
                            yield format_sse("token", {"content": token_text})

                elif ev_type == "on_chain_end" and ev_name == "LangGraph":
                    output = ev_data.get("output") or {}
                    msgs = output.get("messages") or []
                    for msg in reversed(msgs):
                        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                            final_raw_answer = _extract_chunk_text(msg.content)
                            break

            if await request.is_disconnected():
                return

            if not final_raw_answer and streamed_tokens:
                final_raw_answer = "".join(streamed_tokens)

            verification = verify_citations(final_raw_answer, repo_dir, valid_files)
            if not streamed_tokens and verification.cleaned_text:
                yield format_sse("token", {"content": verification.cleaned_text})

            verified_dicts = [c.to_dict() for c in verification.verified_citations]
            rejected_dicts = [r.to_dict() for r in verification.rejected_citations]

            yield format_sse(
                "citations",
                {
                    "citations": verified_dicts,
                    "rejected": rejected_dicts,
                    "cleaned_answer": verification.cleaned_text,
                },
            )

            if verification.cleaned_text:
                await append_thread_turn(
                    redis_client,
                    repo_key,
                    payload.commit_sha,
                    thread_id,
                    query,
                    verification.cleaned_text,
                    ttl_seconds=cfg.qa_cache_ttl_seconds,
                )
                if not prior_history:
                    await set_cached_qa_response(
                        redis_client=redis_client,
                        repo_key=repo_key,
                        commit_sha=payload.commit_sha,
                        query=query,
                        answer=verification.cleaned_text,
                        citations=verified_dicts,
                        trace_steps=collected_trace,
                        ttl_seconds=cfg.qa_cache_ttl_seconds,
                    )

            yield format_sse("done", {"cached": False, "thread_id": thread_id})
        except Exception as exc:
            yield format_sse("error", {"message": f"Chat failed: {exc}", "status_code": 500})
        finally:
            await redis_client.aclose()
            await close_qdrant_client(qdrant_client)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
