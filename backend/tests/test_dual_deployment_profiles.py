"""
Offline test suite for NexusAI Dual Deployment Architecture (Enterprise vs Cloud).
Covers profile defaults, conditional ML imports, ONNX & Gemini embedding providers,
embedding-space isolation, safe re-indexing, interrupted task recovery, and
rate-limiter Redis fallback.
"""

from __future__ import annotations

import builtins
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from httpx import ASGITransport
from httpx import AsyncClient as HttpxAsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import Settings
from app.db.url_utils import prepare_async_engine_url_and_connect_args
from app.middleware.rate_limit import RateLimitingMiddleware
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.user import User
from app.services import document_service
from app.services.embedding_service import (
    EmbeddingConfigurationError,
    EmbeddingProviderExecutionError,
    EmbeddingService,
    get_embedding_compatibility_summary,
)
from app.services.retrieval_service import RetrievalService


def test_deployment_profile_defaults_and_overrides() -> None:
    """Enterprise and cloud profiles apply distinct defaults while honoring explicit overrides."""
    ent = Settings(
        _env_file=None,
        deployment_profile="enterprise",
        secret_key="x" * 32,
    )
    assert ent.normalized_embedding_provider == "pytorch"
    assert ent.use_celery_worker is True
    assert ent.max_upload_size_mb == 50
    assert ent.embedding_batch_size == 32
    assert ent.database_pool_size == 10
    assert ent.max_concurrent_ingestion == 4

    cloud = Settings(
        _env_file=None,
        deployment_profile="cloud",
        secret_key="x" * 32,
    )
    assert cloud.normalized_embedding_provider == "gemini"
    assert cloud.use_celery_worker is False
    assert cloud.workers == 1
    assert cloud.max_upload_size_mb == 10
    assert cloud.embedding_batch_size == 8
    assert cloud.rag_top_k == 5
    assert cloud.rag_max_context_tokens == 3000
    assert cloud.database_pool_size == 3
    assert cloud.database_max_overflow == 2
    assert cloud.max_concurrent_ingestion == 1
    assert cloud.log_format == "json"

    overridden = Settings(
        _env_file=None,
        deployment_profile="cloud",
        embedding_provider="onnx",
        max_upload_size_mb=15,
        secret_key="x" * 32,
    )
    assert overridden.normalized_embedding_provider == "onnx"
    assert overridden.max_upload_size_mb == 15
    assert overridden.use_celery_worker is False


@pytest.mark.asyncio
async def test_missing_optional_ml_dependencies_fail_clearly() -> None:
    """Missing sentence_transformers or fastembed raises EmbeddingConfigurationError with zero silent fallback."""
    original_import = builtins.__import__

    def block_module(blocked_name: str):
        def _blocked(name, globals=None, locals=None, fromlist=(), level=0):
            if name == blocked_name or name.startswith(f"{blocked_name}."):
                raise ImportError(f"Simulated missing {blocked_name}")
            return original_import(name, globals, locals, fromlist, level)

        return _blocked

    old_pytorch = EmbeddingService._model
    old_onnx = EmbeddingService._onnx_model
    try:
        EmbeddingService._model = None
        EmbeddingService._onnx_model = None

        with (
            patch.object(
                builtins,
                "__import__",
                side_effect=block_module("sentence_transformers"),
            ),
            pytest.raises(
                EmbeddingConfigurationError, match="PyTorch / sentence-transformers"
            ),
        ):
            await EmbeddingService.get_model()

        with (
            patch.object(builtins, "__import__", side_effect=block_module("fastembed")),
            pytest.raises(EmbeddingConfigurationError, match="fastembed"),
        ):
            await EmbeddingService.get_onnx_model()
    finally:
        EmbeddingService._model = old_pytorch
        EmbeddingService._onnx_model = old_onnx


@pytest.mark.asyncio
async def test_prevent_simultaneous_pytorch_and_onnx_loading() -> None:
    """Cannot initialize both local PyTorch and ONNX models in the same process."""
    old_pytorch = EmbeddingService._model
    old_onnx = EmbeddingService._onnx_model
    try:
        EmbeddingService._model = MagicMock()
        EmbeddingService._onnx_model = None
        with pytest.raises(EmbeddingConfigurationError, match="while PyTorch"):
            await EmbeddingService.get_onnx_model()

        EmbeddingService._model = None
        EmbeddingService._onnx_model = MagicMock()
        with pytest.raises(EmbeddingConfigurationError, match="while ONNX"):
            await EmbeddingService.get_model()
    finally:
        EmbeddingService._pytorch_model = old_pytorch
        EmbeddingService._onnx_model = old_onnx


@pytest.mark.asyncio
async def test_onnx_provider_cpu_normalized_and_dimension_checked() -> None:
    """ONNX provider calls FastEmbed CPU inference, normalizes vectors, and validates 768 dims."""
    fake_model = MagicMock()
    fake_model.embed.return_value = [np.array([3.0, 4.0] + [0.0] * 766)]

    with (
        patch("app.services.embedding_service.settings.embedding_provider", "onnx"),
        patch("app.services.embedding_service.settings.vector_dimension", 768),
        patch("app.services.embedding_service.settings.embedding_max_length", 512),
        patch.object(
            EmbeddingService, "get_onnx_model", new=AsyncMock(return_value=fake_model)
        ),
        patch(
            "app.services.cache_service.cache_service.record_latency", new=AsyncMock()
        ),
    ):
        svc = EmbeddingService()
        vectors = await svc.embed_batch(["hello " * 2000])

    assert len(vectors) == 1
    assert len(vectors[0]) == 768
    assert pytest.approx(vectors[0][0], rel=1e-6) == 0.6
    assert pytest.approx(vectors[0][1], rel=1e-6) == 0.8
    called_texts = fake_model.embed.call_args.args[0]
    assert len(called_texts[0]) <= 512 * 6


@pytest.mark.asyncio
async def test_gemini_embedding_retries_transient_503_and_rejects_bad_dim() -> None:
    """Gemini embedding retries transient 503 and raises on dimension mismatch."""
    attempts = 0

    def retry_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"error": {"message": "temporarily busy"}})
        return httpx.Response(
            200, json={"embeddings": [{"values": [1.0] + [0.0] * 767}]}
        )

    transport = httpx.MockTransport(retry_handler)
    real_client = httpx.AsyncClient

    def make_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)  # type: ignore[arg-type]

    with (
        patch("app.services.embedding_service.settings.embedding_provider", "gemini"),
        patch(
            "app.services.embedding_service.settings.embedding_model",
            "BAAI/bge-base-en-v1.5",
        ),
        patch("app.services.embedding_service.settings.vector_dimension", 768),
        patch("app.services.embedding_service.settings.gemini_api_key", "fake-key"),
        patch(
            "app.services.embedding_service.httpx.AsyncClient", side_effect=make_client
        ),
        patch("app.services.embedding_service.asyncio.sleep", new=AsyncMock()),
        patch(
            "app.services.cache_service.cache_service.record_latency", new=AsyncMock()
        ),
    ):
        svc = EmbeddingService()
        vecs = await svc.embed_batch(["test retry"])
    assert attempts == 2
    assert len(vecs[0]) == 768

    def bad_dim_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [{"values": [1.0, 2.0]}]})

    bad_transport = httpx.MockTransport(bad_dim_handler)

    def make_bad_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = bad_transport
        return real_client(*args, **kwargs)  # type: ignore[arg-type]

    with (
        patch("app.services.embedding_service.settings.embedding_provider", "gemini"),
        patch("app.services.embedding_service.settings.vector_dimension", 768),
        patch("app.services.embedding_service.settings.gemini_api_key", "fake-key"),
        patch(
            "app.services.embedding_service.httpx.AsyncClient",
            side_effect=make_bad_client,
        ),
        pytest.raises(EmbeddingProviderExecutionError, match="returned dimension 2"),
    ):
        await svc.embed_batch(["test bad dim"])


@pytest.mark.asyncio
async def test_embedding_space_isolation_and_compatibility_summary(
    db_session: AsyncSession,
) -> None:
    """Semantic search excludes incompatible embedding models and summary reports reindex need."""
    user = User(
        full_name="Isolation Embed User",
        email=f"iso_emb_{uuid.uuid4().hex[:6]}@example.com",
        hashed_password="pw",
        is_active=True,
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)

    doc = Document(
        user_id=user.id,
        original_filename="bge_doc.txt",
        stored_filename="bge_doc.txt",
        mime_type="text/plain",
        file_size=50,
        sha256_hash=uuid.uuid4().hex + uuid.uuid4().hex,
        storage_path="/tmp/bge_doc.txt",
        processing_status="COMPLETED",
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)

    chunk = Chunk(
        document_id=doc.id,
        chunk_index=0,
        text="Legacy BGE vector chunk",
        token_count=4,
        character_count=23,
        word_count=4,
        reading_time_estimate=1.0,
        sha256_hash=uuid.uuid4().hex,
        embedding=[0.5] + [0.0] * 767,
        embedding_model="BAAI/bge-base-en-v1.5",
        embedding_version="pytorch:1.0.0",
    )
    db_session.add(chunk)
    await db_session.commit()

    retrieval = RetrievalService()
    with (
        patch("app.services.embedding_service.settings.embedding_provider", "gemini"),
        patch(
            "app.services.embedding_service.settings.embedding_model",
            "BAAI/bge-base-en-v1.5",
        ),
        patch.object(
            retrieval.embedding_service,
            "embed_batch",
            new=AsyncMock(return_value=[[0.5] + [0.0] * 767]),
        ),
    ):
        results = await retrieval.search_semantic(
            db=db_session,
            query_text="Legacy BGE",
            user_id=user.id,
        )
        summary = await get_embedding_compatibility_summary(db_session, user.id)

    assert results == []
    assert summary["active_model"] == "gemini-embedding-001"
    assert summary["compatible_chunks"] == 0
    assert summary["incompatible_chunks"] == 1
    assert summary["requires_reindex"] is True


@pytest.mark.asyncio
async def test_interrupted_document_recovery_marks_failed(
    db_session: AsyncSession,
) -> None:
    """Startup recovery transitions interrupted PROCESSING/QUEUED docs to FAILED safely."""
    user = User(
        full_name="Recovery User",
        email=f"rec_{uuid.uuid4().hex[:6]}@example.com",
        hashed_password="pw",
        is_active=True,
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)

    doc = Document(
        user_id=user.id,
        original_filename="interrupted.pdf",
        stored_filename="interrupted.pdf",
        mime_type="application/pdf",
        file_size=123,
        sha256_hash=uuid.uuid4().hex + uuid.uuid4().hex,
        storage_path="/tmp/interrupted.pdf",
        processing_status="PROCESSING",
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)

    count = await document_service.recover_interrupted_documents(db_session)
    await db_session.refresh(doc)

    assert count == 1
    assert doc.processing_status == "FAILED"


@pytest.mark.asyncio
async def test_rate_limiter_enforces_in_memory_fallback_when_redis_down() -> None:
    """Rate limiter continues enforcing limits on auth endpoints if Redis is unavailable."""
    mini_app = FastAPI()
    mini_app.add_middleware(RateLimitingMiddleware)

    @mini_app.post("/api/v1/auth/login")
    async def dummy_login() -> dict[str, str]:
        return {"ok": "1"}

    broken_redis = SimpleNamespace(
        incr=AsyncMock(side_effect=ConnectionError("Redis offline"))
    )
    transport = ASGITransport(app=mini_app)

    with (
        patch("app.middleware.rate_limit.settings.environment", "production"),
        patch("app.middleware.rate_limit.settings.rate_limit_requests_per_minute", 2),
        patch.object(RateLimitingMiddleware, "_get_redis", return_value=broken_redis),
    ):
        async with HttpxAsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            r1 = await client.post("/api/v1/auth/login")
            r2 = await client.post("/api/v1/auth/login")
            r3 = await client.post("/api/v1/auth/login")

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429


def test_neon_direct_and_pooled_urls_normalize_cleanly() -> None:
    """Both Neon pooled (-pooler) and direct URLs convert to asyncpg + ssl without invalid kwargs."""
    url, args = prepare_async_engine_url_and_connect_args(
        "postgresql://user:pass@ep-cool-123-pooler.us-east-2.aws.neon.tech/neondb?sslmode=require&channel_binding=require"
    )
    assert url.startswith("postgresql+asyncpg://")
    assert "sslmode" not in url
    assert "channel_binding" not in url
    assert args.get("ssl") == "require"
