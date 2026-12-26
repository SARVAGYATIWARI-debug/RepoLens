"""Redis client factory, connectivity health check, and QA response caching."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import redis.asyncio as aioredis

from backend.config import Settings, get_settings


def create_redis_client(settings: Optional[Settings] = None) -> aioredis.Redis:
    """Create an async Redis client configured with short timeouts."""
    cfg = settings or get_settings()
    return aioredis.from_url(
        cfg.redis_url,
        encoding="utf-8",
        decode_responses=True,
        socket_connect_timeout=cfg.healthcheck_timeout_seconds,
        socket_timeout=cfg.healthcheck_timeout_seconds,
    )


async def check_redis_health(settings: Optional[Settings] = None) -> Tuple[bool, str]:
    """Verify actual Redis connectivity by sending PING."""
    client = create_redis_client(settings)
    try:
        pong = await client.ping()
        if pong:
            return True, "connected"
        return False, "unexpected ping response"
    except Exception as exc:
        msg = str(exc).strip() or type(exc).__name__
        return False, f"connection error: {msg}"
    finally:
        await client.aclose()


def normalize_qa_query(query: str) -> str:
    """Normalize whitespace and casing for deterministic QA cache keys."""
    return re.sub(r"\s+", " ", (query or "").strip().lower())


def qa_cache_key(repo_key: str, commit_sha: str, query: str) -> str:
    """Build Redis QA cache key qa:{repo_key}:{commit_sha}:{sha256(normalized_query)}."""
    digest = hashlib.sha256(normalize_qa_query(query).encode("utf-8")).hexdigest()
    return f"qa:{repo_key}:{commit_sha}:{digest}"


async def get_cached_qa_response(
    redis_client: aioredis.Redis,
    repo_key: str,
    commit_sha: str,
    query: str,
) -> Optional[Dict[str, Any]]:
    """Fetch cached verified QA answer + citations from Redis if present."""
    raw = await redis_client.get(qa_cache_key(repo_key, commit_sha, query))
    if not raw:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


async def set_cached_qa_response(
    redis_client: aioredis.Redis,
    repo_key: str,
    commit_sha: str,
    query: str,
    answer: str,
    citations: List[Dict[str, Any]],
    trace_steps: Optional[List[Dict[str, Any]]] = None,
    ttl_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    """Store verified QA answer + citations in Redis with configurable TTL."""
    ttl = ttl_seconds if ttl_seconds is not None else get_settings().qa_cache_ttl_seconds
    payload: Dict[str, Any] = {
        "answer": answer,
        "citations": citations,
        "trace_steps": trace_steps or [],
        "cached_at": datetime.now(timezone.utc).isoformat(),
    }
    await redis_client.set(
        qa_cache_key(repo_key, commit_sha, query),
        json.dumps(payload),
        ex=ttl,
    )
    return payload


def thread_history_key(repo_key: str, commit_sha: str, thread_id: str) -> str:
    """Build Redis conversation history key scoped to repository commit and thread."""
    return f"chat_thread:{repo_key}:{commit_sha}:{thread_id}"


async def get_thread_history(
    redis_client: aioredis.Redis,
    repo_key: str,
    commit_sha: str,
    thread_id: str,
) -> List[Dict[str, str]]:
    """Fetch recent conversation messages ([{role, content}, ...]) for a chat thread."""
    if not thread_id:
        return []
    raw = await redis_client.get(thread_history_key(repo_key, commit_sha, thread_id))
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            return []
        cleaned: List[Dict[str, str]] = []
        for item in parsed:
            if (
                isinstance(item, dict)
                and item.get("role") in {"user", "assistant"}
                and isinstance(item.get("content"), str)
                and item["content"].strip()
            ):
                cleaned.append({"role": item["role"], "content": item["content"]})
        return cleaned
    except ValueError:
        return []


async def append_thread_turn(
    redis_client: aioredis.Redis,
    repo_key: str,
    commit_sha: str,
    thread_id: str,
    user_query: str,
    assistant_answer: str,
    *,
    max_messages: int = 12,
    ttl_seconds: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Append a user + assistant turn to Redis thread history, keeping the most recent messages."""
    if not thread_id:
        return []
    ttl = ttl_seconds if ttl_seconds is not None else get_settings().qa_cache_ttl_seconds
    history = await get_thread_history(redis_client, repo_key, commit_sha, thread_id)
    if user_query.strip():
        history.append({"role": "user", "content": user_query.strip()})
    if assistant_answer.strip():
        history.append({"role": "assistant", "content": assistant_answer.strip()})
    trimmed = history[-max_messages:]
    await redis_client.set(
        thread_history_key(repo_key, commit_sha, thread_id),
        json.dumps(trimmed),
        ex=ttl,
    )
    return trimmed
