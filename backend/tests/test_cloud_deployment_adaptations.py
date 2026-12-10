"""
Offline unit tests for free-tier cloud deployment adaptations:
  - Cloudflare R2 SigV4 storage service & r2:// document lifecycle
  - Gemini 768-dim embedding provider (no PyTorch/SentenceTransformer import)
  - FastAPI BackgroundTasks fallback when USE_CELERY_WORKER=False
  - Production R2 credential validation in Settings
"""

from __future__ import annotations

import io
import math
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import BackgroundTasks, UploadFile
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import Settings
from app.models.document import Document
from app.models.user import User
from app.services import document_service, processing_service
from app.services.embedding_service import EmbeddingService
from app.services.storage_service import (
    R2StorageClient,
    _sigv4_headers,
    delete_stored_file,
    is_r2_storage_path,
    resolve_readable_file,
)


def test_settings_r2_validation_requires_credentials() -> None:
    """STORAGE_BACKEND='r2' must fail closed if R2 credentials are incomplete."""
    with pytest.raises(ValidationError, match="STORAGE_BACKEND='r2' requires"):
        Settings(
            environment="development",
            storage_backend="r2",
            r2_bucket_name="nexusai-docs",
            r2_account_id=None,
            r2_endpoint_url=None,
            r2_access_key_id=None,
            r2_secret_access_key=None,
        )

    cfg = Settings(
        environment="development",
        storage_backend="r2",
        r2_account_id="acct123",
        r2_bucket_name="nexusai-docs",
        r2_access_key_id="key123",
        r2_secret_access_key="secret123",
    )
    assert cfg.storage_backend == "r2"


def test_sigv4_headers_format() -> None:
    """SigV4 signer produces expected Authorization and x-amz-* headers."""
    headers = _sigv4_headers(
        method="PUT",
        url="https://acct123.r2.cloudflarestorage.com/nexusai-docs/uploads/test.txt",
        access_key_id="AKIA_TEST",
        secret_access_key="SECRET_TEST",
        payload=b"hello world",
        content_type="text/plain",
    )
    assert headers["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIA_TEST/")
    assert (
        "SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date"
        in headers["Authorization"]
    )
    assert len(headers["x-amz-content-sha256"]) == 64
    assert headers["Content-Type"] == "text/plain"


@pytest.mark.asyncio
async def test_r2_storage_put_download_and_delete(tmp_path: Path) -> None:
    """R2StorageClient uploads, downloads to temp file, and deletes via mocked httpx."""
    src_file = tmp_path / "sample.txt"
    src_file.write_bytes(b"enterprise rag r2 content")

    captured: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request.method, str(request.url)))
        if request.method == "PUT":
            assert request.content == b"enterprise rag r2 content"
            return httpx.Response(200)
        if request.method == "GET":
            return httpx.Response(200, content=b"enterprise rag r2 content")
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(405)

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def make_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)  # type: ignore[arg-type]

    with (
        patch("app.services.storage_service.settings.storage_dir", str(tmp_path)),
        patch("app.services.storage_service.settings.r2_account_id", "acct123"),
        patch("app.services.storage_service.settings.r2_bucket_name", "nexusai-docs"),
        patch("app.services.storage_service.settings.r2_access_key_id", "key123"),
        patch(
            "app.services.storage_service.settings.r2_secret_access_key",
            Settings(r2_secret_access_key="secret123").r2_secret_access_key,
        ),
        patch(
            "app.services.storage_service.httpx.AsyncClient", side_effect=make_client
        ),
    ):
        client = R2StorageClient()
        uri = await client.put_file(src_file, "uploads/doc1.txt", "text/plain")
        assert uri == "r2://uploads/doc1.txt"
        assert is_r2_storage_path(uri)

        readable_path, cleanup = await resolve_readable_file(uri, suffix=".txt")
        assert cleanup is True
        assert readable_path.read_bytes() == b"enterprise rag r2 content"
        readable_path.unlink(missing_ok=True)

        await delete_stored_file(uri)

    assert [m for m, _ in captured] == ["PUT", "GET", "DELETE"]


@pytest.mark.asyncio
async def test_gemini_embedding_provider_768_dim_without_torch() -> None:
    """EMBEDDING_PROVIDER='gemini' calls batchEmbedContents with 768 dims and L2-normalizes."""
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured_payload.update(json.loads(request.content.decode("utf-8")))
        assert request.headers.get("x-goog-api-key") == "fake-gemini-key"
        vec = [3.0, 4.0] + [0.0] * 766
        return httpx.Response(200, json={"embeddings": [{"values": vec}]})

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def make_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)  # type: ignore[arg-type]

    mock_get_model = AsyncMock(
        side_effect=AssertionError(
            "EmbeddingService.get_model must not be invoked when EMBEDDING_PROVIDER='gemini'"
        )
    )
    with (
        patch.object(EmbeddingService, "_model", None),
        patch.object(EmbeddingService, "get_model", new=mock_get_model),
        patch("app.services.embedding_service.settings.embedding_provider", "gemini"),
        patch(
            "app.services.embedding_service.settings.embedding_model",
            "BAAI/bge-base-en-v1.5",
        ),
        patch("app.services.embedding_service.settings.vector_dimension", 768),
        patch(
            "app.services.embedding_service.settings.gemini_api_key", "fake-gemini-key"
        ),
        patch(
            "app.services.embedding_service.httpx.AsyncClient", side_effect=make_client
        ),
        patch(
            "app.services.cache_service.cache_service.record_latency", new=AsyncMock()
        ),
    ):
        svc = EmbeddingService()
        assert svc.resolve_effective_model_name() == "gemini-embedding-001"
        vectors = await svc.embed_batch(["hello enterprise rag"])
        assert EmbeddingService._model is None

    assert len(vectors) == 1
    assert len(vectors[0]) == 768
    assert math.isclose(vectors[0][0], 0.6, rel_tol=1e-6)
    assert math.isclose(vectors[0][1], 0.8, rel_tol=1e-6)
    reqs = captured_payload["requests"]
    assert isinstance(reqs, list) and reqs[0]["outputDimensionality"] == 768
    assert mock_get_model.await_count == 0


@pytest.mark.asyncio
async def test_upload_uses_background_tasks_when_celery_disabled(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    """When use_celery_worker=False, upload_document schedules FastAPI BackgroundTasks instead of Celery."""
    user = User(
        full_name="Cloud User",
        email=f"cloud_{uuid.uuid4().hex[:6]}@example.com",
        hashed_password="pw",
        is_active=True,
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)

    upload = UploadFile(
        filename="policy.txt",
        file=io.BytesIO(b"Sample enterprise document body."),
        headers={"content-type": "text/plain"},
    )
    bg = BackgroundTasks()

    with (
        patch("app.services.document_service.settings.storage_dir", str(tmp_path)),
        patch("app.services.document_service.settings.storage_backend", "local"),
        patch("app.services.document_service.settings.use_celery_worker", False),
        patch("app.tasks.document_tasks.process_document.delay") as mock_delay,
    ):
        resp = await document_service.upload_document(
            db=db_session,
            user_id=user.id,
            file=upload,
            background_tasks=bg,
        )

    assert resp.processing_status == "QUEUED"
    mock_delay.assert_not_called()
    assert len(bg.tasks) == 1
    assert bg.tasks[0].func is document_service.run_inprocess_document_processing


@pytest.mark.asyncio
async def test_processing_service_cleans_up_r2_temp_file(
    db_session: AsyncSession, tmp_path: Path
) -> None:
    """process_document_file downloads r2:// file to temp, extracts text, and deletes temp file."""
    user = User(
        full_name="R2 Extract User",
        email=f"r2ext_{uuid.uuid4().hex[:6]}@example.com",
        hashed_password="pw",
        is_active=True,
    )
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)

    doc = Document(
        user_id=user.id,
        original_filename="r2_doc.txt",
        stored_filename="r2_doc.txt",
        mime_type="text/plain",
        file_size=24,
        sha256_hash=uuid.uuid4().hex + uuid.uuid4().hex,
        storage_path="r2://uploads/r2_doc.txt",
        processing_status="PROCESSING",
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)

    temp_downloaded = tmp_path / "downloaded_r2.txt"
    temp_downloaded.write_text("Hello from Cloudflare R2", encoding="utf-8")

    with patch(
        "app.services.processing_service.resolve_readable_file",
        new=AsyncMock(return_value=(temp_downloaded, True)),
    ):
        processed = await processing_service.process_document_file(db_session, doc.id)

    assert "Hello from Cloudflare R2" in processed.clean_text
    assert not temp_downloaded.exists()
