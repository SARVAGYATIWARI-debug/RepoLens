"""Unit tests for Stage 4: Embedding generation, deterministic IDs, batching & Qdrant indexing."""

from __future__ import annotations

import hashlib
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from qdrant_client import models

from backend.config import Settings
from backend.core.qdrant_client import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    QdrantSchemaError,
    ensure_repolens_collection,
)
from backend.ingestion.phase2_index import (
    CodeChunk,
    DenseEmbedder,
    EmbeddingError,
    SparseBM25Embedder,
    compute_point_id,
    extract_retry_delay_seconds,
    index_chunks_to_qdrant,
    iter_token_aware_batches,
)


def _make_chunk(idx: int, repo_key: str = "owner/repo", commit_sha: str = "sha2") -> CodeChunk:
    raw = f"def fn_{idx}():\n    return {idx}\n"
    return CodeChunk(
        repo_key=repo_key,
        commit_sha=commit_sha,
        file_path=f"src/mod_{idx}.py",
        symbol_name=f"fn_{idx}",
        node_type="function",
        file_type="code",
        language="python",
        start_line=1,
        end_line=2,
        imports=[],
        raw_code=raw,
        text=f"File: src/mod_{idx}.py\nScope: fn_{idx}\nImports: none\nLines: 1-2\n---\n{raw}",
        content_hash=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    )


def test_compute_point_id_deterministic_uuid5() -> None:
    p1 = compute_point_id("owner/repo", "src/app.py", 10, "abc123")
    p2 = compute_point_id("owner/repo", "src/app.py", 10, "abc123")
    p3 = compute_point_id("owner/repo", "src/app.py", 11, "abc123")
    assert p1 == p2
    assert p1 != p3

    expected_digest = hashlib.sha256(b"owner/repo:src/app.py:10:abc123").hexdigest()
    assert p1 == str(uuid.uuid5(uuid.NAMESPACE_URL, expected_digest))


async def test_ensure_repolens_collection_creates_schema_with_embedding_dim() -> None:
    settings = Settings(_env_file=None, EMBEDDING_DIM=768, qdrant_url="http://localhost:6333")
    client = AsyncMock()
    client.collection_exists = AsyncMock(return_value=False)
    client.create_collection = AsyncMock()
    client.create_payload_index = AsyncMock()

    await ensure_repolens_collection(client, settings)

    client.create_collection.assert_awaited_once()
    kwargs = client.create_collection.call_args.kwargs
    assert kwargs["collection_name"] == "repolens_chunks"
    assert kwargs["vectors_config"][DENSE_VECTOR_NAME].size == 768
    assert kwargs["vectors_config"][DENSE_VECTOR_NAME].distance == models.Distance.COSINE
    assert kwargs["sparse_vectors_config"][SPARSE_VECTOR_NAME].modifier == models.Modifier.IDF
    assert client.create_payload_index.await_count == 4


async def test_ensure_repolens_collection_rejects_dimension_mismatch() -> None:
    settings = Settings(_env_file=None, EMBEDDING_DIM=768, qdrant_url="http://localhost:6333")
    client = AsyncMock()
    client.collection_exists = AsyncMock(return_value=True)
    client.get_collection = AsyncMock(
        return_value=SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors={DENSE_VECTOR_NAME: SimpleNamespace(size=1024)}
                )
            )
        )
    )

    with pytest.raises(QdrantSchemaError, match="768"):
        await ensure_repolens_collection(client, settings)


async def test_dense_embedder_openai_and_dim_validation() -> None:
    settings = Settings(_env_file=None, openai_api_key="sk-test", embedding_provider="openai", EMBEDDING_DIM=8)
    embedder = DenseEmbedder(settings)

    fake_resp = SimpleNamespace(data=[SimpleNamespace(embedding=[0.1] * 8)])
    fake_client = MagicMock()
    fake_client.embeddings.create = AsyncMock(return_value=fake_resp)

    with patch("backend.ingestion.phase2_index.AsyncOpenAI", return_value=fake_client):
        vectors = await embedder.embed_batch(["hello"])
    assert len(vectors) == 1
    assert len(vectors[0]) == 8

    # Dimension mismatch should raise EmbeddingError
    bad_resp = SimpleNamespace(data=[SimpleNamespace(embedding=[0.1] * 4)])
    fake_client.embeddings.create = AsyncMock(return_value=bad_resp)
    with patch("backend.ingestion.phase2_index.AsyncOpenAI", return_value=fake_client):
        with pytest.raises(EmbeddingError, match="dimension mismatch"):
            await embedder.embed_batch(["hello"])


async def test_dense_embedder_missing_keys_raise() -> None:
    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY"):
        await DenseEmbedder(Settings(_env_file=None, embedding_provider="openai", openai_api_key="")).embed_batch(["x"])
    with pytest.raises(EmbeddingError, match="GEMINI_API_KEY"):
        await DenseEmbedder(Settings(_env_file=None, embedding_provider="gemini", gemini_api_key="")).embed_batch(["x"])


async def test_sparse_bm25_embedder_converts_vectors() -> None:
    fake_model = MagicMock()
    fake_model.embed.return_value = [SimpleNamespace(indices=[1, 5, 9], values=[0.5, 1.2, 0.8])]

    embedder = SparseBM25Embedder("Qdrant/bm25")
    with patch("backend.ingestion.phase2_index.SparseTextEmbedding", return_value=fake_model):
        res = await embedder.embed_batch(["verify_token jwt"])

    assert len(res) == 1
    assert isinstance(res[0], models.SparseVector)
    assert res[0].indices == [1, 5, 9]
    assert res[0].values == [0.5, 1.2, 0.8]


async def test_index_chunks_batching_and_content_hash_reuse() -> None:
    settings = Settings(_env_file=None, EMBEDDING_DIM=4, embedding_batch_size=64)
    chunks = [_make_chunk(i) for i in range(130)]

    # Mark first 10 chunks as already existing in Qdrant
    existing_records = [
        SimpleNamespace(id=compute_point_id("owner/repo", c.file_path, c.start_line, c.content_hash))
        for c in chunks[:10]
    ]

    qdrant_client = AsyncMock()
    qdrant_client.collection_exists = AsyncMock(return_value=True)
    qdrant_client.get_collection = AsyncMock(
        return_value=SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors={DENSE_VECTOR_NAME: SimpleNamespace(size=4)}))
        )
    )
    qdrant_client.scroll = AsyncMock(return_value=(existing_records, None))
    qdrant_client.set_payload = AsyncMock()
    qdrant_client.upsert = AsyncMock()

    dense_mock = AsyncMock()
    dense_mock.embed_batch = AsyncMock(side_effect=lambda texts: [[0.25] * 4 for _ in texts])

    sparse_mock = AsyncMock()
    sparse_mock.embed_batch = AsyncMock(
        side_effect=lambda texts: [models.SparseVector(indices=[1], values=[1.0]) for _ in texts]
    )

    stats = await index_chunks_to_qdrant(
        qdrant_client=qdrant_client,
        chunks=chunks,
        repo_key="owner/repo",
        commit_sha="sha2",
        settings=settings,
        dense_embedder=dense_mock,
        sparse_embedder=sparse_mock,
    )

    assert stats.total_chunks == 130
    assert stats.reused_chunks == 10
    assert stats.embedded_chunks == 120
    assert stats.batches_processed == 2  # 64 + 56

    qdrant_client.set_payload.assert_awaited_once()
    assert len(qdrant_client.set_payload.call_args.kwargs["points"]) == 10
    assert qdrant_client.set_payload.call_args.kwargs["payload"] == {"commit_sha": "sha2"}

    assert qdrant_client.upsert.await_count == 2
    batch1_points = qdrant_client.upsert.call_args_list[0].kwargs["points"]
    batch2_points = qdrant_client.upsert.call_args_list[1].kwargs["points"]
    assert len(batch1_points) == 64
    assert len(batch2_points) == 56
    assert DENSE_VECTOR_NAME in batch1_points[0].vector
    assert SPARSE_VECTOR_NAME in batch1_points[0].vector
    assert batch1_points[0].payload["commit_sha"] == "sha2"


def test_iter_token_aware_batches_respects_token_cap() -> None:
    # Each chunk ~ 20,000 chars (~5,000 tokens); max_tokens=12,000 should yield 2 items/batch
    big_chunks = []
    for idx in range(5):
        raw = "x" * 20000
        chunk = CodeChunk(
            repo_key="owner/repo",
            commit_sha="sha1",
            file_path=f"src/f{idx}.py",
            symbol_name=f"f{idx}",
            node_type="module",
            file_type="code",
            language="python",
            start_line=1,
            end_line=1,
            raw_code=raw,
            text=raw,
            content_hash=f"h{idx}",
        )
        big_chunks.append((f"id-{idx}", chunk))

    batches = iter_token_aware_batches(big_chunks, max_items=64, max_tokens=12000)
    assert [len(b) for b in batches] == [2, 2, 1]


def test_extract_retry_delay_seconds() -> None:
    err1 = RuntimeError("429 RESOURCE_EXHAUSTED: limit exceeded, retryDelay: '11s'.")
    assert extract_retry_delay_seconds(err1) == 13.0

    err2 = RuntimeError("429 Too Many Requests")
    assert extract_retry_delay_seconds(err2, default_seconds=20.0) == 22.0


async def test_dense_embedder_retries_on_429_and_emits_wait_callback() -> None:
    settings = Settings(
        _env_file=None,
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        gemini_api_key="AIza-test",
        EMBEDDING_DIM=4,
    )
    embedder = DenseEmbedder(settings)
    wait_events: list[tuple[float, int, int]] = []

    async def on_wait(secs: float, attempt: int, max_retries: int) -> None:
        wait_events.append((secs, attempt, max_retries))

    call_count = 0

    async def fake_once(texts: list[str]) -> list[list[float]]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: retryDelay: '11s'")
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    with (
        patch.object(embedder, "_embed_once", side_effect=fake_once),
        patch("backend.ingestion.phase2_index.asyncio.sleep", new=AsyncMock()) as sleep_mock,
    ):
        vecs = await embedder.embed_batch(["hello"], on_retry_wait=on_wait)

    assert vecs == [[0.5, 0.5, 0.5, 0.5]]
    assert call_count == 2
    assert wait_events == [(13.0, 1, 5)]
    sleep_mock.assert_awaited_once_with(13.0)
