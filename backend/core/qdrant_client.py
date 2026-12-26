"""Qdrant client factory, collection setup, health checks, and hybrid upsert helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from qdrant_client import AsyncQdrantClient, models

from backend.config import Settings, get_settings

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

# Cache local embedded Qdrant clients per resolved directory to avoid portalocker lock collisions.
_LOCAL_QDRANT_CLIENTS: Dict[str, AsyncQdrantClient] = {}


class QdrantSchemaError(RuntimeError):
    """Raised when an existing Qdrant collection has an incompatible vector configuration."""


def create_qdrant_client(settings: Optional[Settings] = None) -> AsyncQdrantClient:
    """Create an async Qdrant client (local embedded disk storage or remote URL + API key)."""
    cfg = settings or get_settings()
    if cfg.is_qdrant_local:
        local_dir = cfg.resolved_qdrant_local_path
        local_dir.mkdir(parents=True, exist_ok=True)
        key = str(local_dir)
        client = _LOCAL_QDRANT_CLIENTS.get(key)
        if client is None:
            client = AsyncQdrantClient(path=key)
            _LOCAL_QDRANT_CLIENTS[key] = client
        return client

    return AsyncQdrantClient(
        url=cfg.qdrant_url,
        api_key=cfg.qdrant_api_key or None,
        timeout=max(cfg.healthcheck_timeout_seconds, 10.0),
    )


async def close_qdrant_client(client: Optional[AsyncQdrantClient]) -> None:
    """Close remote Qdrant clients per request while keeping shared local disk clients open."""
    if client is None:
        return
    if any(shared is client for shared in _LOCAL_QDRANT_CLIENTS.values()):
        return
    await client.close()


async def close_all_local_qdrant_clients() -> None:
    """Close and clear all cached local embedded Qdrant clients (e.g., on app shutdown)."""
    for key in list(_LOCAL_QDRANT_CLIENTS.keys()):
        client = _LOCAL_QDRANT_CLIENTS.pop(key)
        await client.close()


async def check_qdrant_health(settings: Optional[Settings] = None) -> Tuple[bool, str]:
    """Verify actual Qdrant connectivity (local embedded disk or remote server)."""
    cfg = settings or get_settings()
    if cfg.is_qdrant_local:
        try:
            client = create_qdrant_client(cfg)
            await client.get_collections()
            return True, f"connected (local: {cfg.resolved_qdrant_local_path.name})"
        except Exception as exc:
            msg = str(exc).strip() or type(exc).__name__
            return False, f"local storage error: {msg}"

    client = AsyncQdrantClient(
        url=cfg.qdrant_url,
        api_key=cfg.qdrant_api_key or None,
        timeout=cfg.healthcheck_timeout_seconds,
    )
    try:
        await client.get_collections()
        return True, "connected"
    except Exception as exc:
        msg = str(exc).strip() or type(exc).__name__
        return False, f"connection error: {msg}"
    finally:
        await client.close()


async def ensure_repolens_collection(
    client: AsyncQdrantClient,
    settings: Optional[Settings] = None,
) -> None:
    """Create the repolens_chunks collection if missing and validate dense dimensions."""
    cfg = settings or get_settings()
    collection_name = cfg.qdrant_collection_name
    expected_dim = cfg.EMBEDDING_DIM

    exists = await client.collection_exists(collection_name=collection_name)
    if not exists:
        await client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=expected_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False),
                    modifier=models.Modifier.IDF,
                )
            },
        )
        if not cfg.is_qdrant_local:
            for field_name in ("repo_key", "commit_sha", "language", "file_path"):
                await client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
        return

    info = await client.get_collection(collection_name=collection_name)
    vectors_cfg = info.config.params.vectors
    if isinstance(vectors_cfg, dict) and DENSE_VECTOR_NAME in vectors_cfg:
        actual_dim = vectors_cfg[DENSE_VECTOR_NAME].size
        if actual_dim != expected_dim:
            raise QdrantSchemaError(
                f"Qdrant collection '{collection_name}' has dense size {actual_dim}, "
                f"but EMBEDDING_DIM is configured as {expected_dim}."
            )


async def fetch_existing_point_ids(
    client: AsyncQdrantClient,
    collection_name: str,
    repo_key: str,
) -> Set[str]:
    """Scroll existing point IDs stored for a repository to support content_hash reuse."""
    existing_ids: Set[str] = set()
    repo_filter = models.Filter(
        must=[models.FieldCondition(key="repo_key", match=models.MatchValue(value=repo_key))]
    )
    offset = None
    while True:
        records, next_offset = await client.scroll(
            collection_name=collection_name,
            scroll_filter=repo_filter,
            limit=256,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        for record in records:
            existing_ids.add(str(record.id))
        if next_offset is None:
            break
        offset = next_offset
    return existing_ids


async def update_points_commit_sha(
    client: AsyncQdrantClient,
    collection_name: str,
    point_ids: List[str],
    commit_sha: str,
) -> None:
    """Update commit_sha payload on reused unchanged points without re-embedding."""
    if not point_ids:
        return
    await client.set_payload(
        collection_name=collection_name,
        payload={"commit_sha": commit_sha},
        points=point_ids,
    )


async def upsert_points_batch(
    client: AsyncQdrantClient,
    collection_name: str,
    points: List[models.PointStruct],
) -> None:
    """Upsert a batch of PointStruct items into Qdrant."""
    if not points:
        return
    await client.upsert(
        collection_name=collection_name,
        points=points,
        wait=True,
    )


@dataclass(frozen=True)
class HybridSearchHit:
    """Normalized search result returned from Qdrant RRF hybrid search."""

    score: float
    repo_key: str
    commit_sha: str
    file_path: str
    symbol_name: str
    node_type: str
    file_type: str
    language: str
    start_line: int
    end_line: int
    imports: List[str] = field(default_factory=list)
    text: str = ""


def _is_exact_file_path(file_filter: str) -> bool:
    stripped = file_filter.strip()
    if not stripped or stripped.endswith("/"):
        return False
    return "." in stripped.rsplit("/", 1)[-1]


def build_search_filter(
    repo_key: str,
    commit_sha: str,
    file_filter: Optional[str] = None,
    language: Optional[str] = None,
) -> models.Filter:
    """Construct strict Qdrant payload filter scoped to repo_key and commit_sha."""
    must_conditions: List[models.Condition] = [
        models.FieldCondition(key="repo_key", match=models.MatchValue(value=repo_key)),
        models.FieldCondition(key="commit_sha", match=models.MatchValue(value=commit_sha)),
    ]
    if language and language.strip():
        must_conditions.append(
            models.FieldCondition(key="language", match=models.MatchValue(value=language.strip().lower()))
        )
    if file_filter and _is_exact_file_path(file_filter):
        must_conditions.append(
            models.FieldCondition(key="file_path", match=models.MatchValue(value=file_filter.strip()))
        )
    return models.Filter(must=must_conditions)


async def hybrid_search(
    client: AsyncQdrantClient,
    collection_name: str,
    repo_key: str,
    commit_sha: str,
    dense_vector: List[float],
    sparse_vector: models.SparseVector,
    limit: int = 8,
    file_filter: Optional[str] = None,
    language: Optional[str] = None,
) -> List[HybridSearchHit]:
    """Run Qdrant Dense + Sparse BM25 hybrid retrieval merged with Reciprocal Rank Fusion (RRF)."""
    query_filter = build_search_filter(
        repo_key=repo_key,
        commit_sha=commit_sha,
        file_filter=file_filter,
        language=language,
    )

    partial_filter = None
    if file_filter and file_filter.strip() and not _is_exact_file_path(file_filter):
        partial_filter = file_filter.strip().lower()

    fetch_limit = max(limit * 4, 24) if partial_filter else limit
    prefetch_limit = max(fetch_limit * 3, 25)

    response = await client.query_points(
        collection_name=collection_name,
        prefetch=[
            models.Prefetch(
                query=dense_vector,
                using=DENSE_VECTOR_NAME,
                filter=query_filter,
                limit=prefetch_limit,
            ),
            models.Prefetch(
                query=sparse_vector,
                using=SPARSE_VECTOR_NAME,
                filter=query_filter,
                limit=prefetch_limit,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=query_filter,
        limit=fetch_limit,
        with_payload=True,
    )

    hits: List[HybridSearchHit] = []
    for point in response.points:
        payload = point.payload or {}
        # Enforce repository isolation defensively even on mocked/filtered results
        if payload.get("repo_key") != repo_key or payload.get("commit_sha") != commit_sha:
            continue
        fp = str(payload.get("file_path", ""))
        if partial_filter and partial_filter not in fp.lower():
            continue

        hits.append(
            HybridSearchHit(
                score=float(point.score or 0.0),
                repo_key=str(payload.get("repo_key", repo_key)),
                commit_sha=str(payload.get("commit_sha", commit_sha)),
                file_path=fp,
                symbol_name=str(payload.get("symbol_name", "")),
                node_type=str(payload.get("node_type", "")),
                file_type=str(payload.get("file_type", "code")),
                language=str(payload.get("language", "")),
                start_line=int(payload.get("start_line", 1)),
                end_line=int(payload.get("end_line", 1)),
                imports=list(payload.get("imports") or []),
                text=str(payload.get("text", "")),
            )
        )
        if len(hits) >= limit:
            break

    return hits
