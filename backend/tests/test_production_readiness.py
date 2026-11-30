"""
Enterprise RAG AI Assistant — Production Readiness & Tenant Isolation Tests
===========================================================================
Covers critical production hardening & multi-user isolation checks offline:
  - Neon asyncpg URL normalization (`sslmode`, `channel_binding`, `postgres://`)
  - Upstash `rediss://` TLS compatibility for Celery broker/result backend
  - Production Settings guards (`DEBUG=true` rejected in production)
  - Strict tenant isolation on `/jobs/{job_id}`
  - Sanitized error responses on `/rag/query` 500 failures
  - End-to-end 2-user isolation across documents, chats, memories, search,
    GitHub OAuth vault, and Google Drive OAuth vault
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
from celery import Celery
from httpx import AsyncClient
from sqlalchemy.engine.url import make_url
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.config.settings import Settings, settings
from app.db.url_utils import (
    prepare_async_engine_url_and_connect_args,
    prepare_celery_redis_url,
)
from app.models.chunk import Chunk
from app.models.document import Document
from app.services.embedding_service import EmbeddingService
from app.services.oauth_vault_service import OAuthVaultService


async def _register_and_login(
    client: AsyncClient, email: str
) -> tuple[uuid.UUID, dict[str, str]]:
    password = "SecureTestPassword123!"
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "full_name": email.split("@")[0]},
    )
    assert reg.status_code in (200, 201)
    user_id = uuid.UUID(reg.json()["id"])
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200
    return user_id, {"Authorization": f"Bearer {login.json()['access_token']}"}


class TestCloudUrlAndProductionConfigHardening:
    """Validates Neon asyncpg URL parsing, Upstash Celery TLS, and production guards."""

    def test_neon_sslmode_and_channel_binding_normalized_for_asyncpg(self) -> None:
        neon_url = (
            "postgres://user:pass@ep-cool-pine.us-east-2.aws.neon.tech/neondb"
            "?sslmode=require&channel_binding=require"
        )
        cleaned_url, connect_args = prepare_async_engine_url_and_connect_args(neon_url)
        assert cleaned_url.startswith("postgresql+asyncpg://")
        assert "sslmode" not in cleaned_url
        assert "channel_binding" not in cleaned_url
        assert connect_args.get("ssl") == "require"

        engine = create_async_engine(cleaned_url, connect_args=connect_args)
        _, dialect_kwargs = engine.dialect.create_connect_args(make_url(cleaned_url))
        assert "sslmode" not in dialect_kwargs
        assert "channel_binding" not in dialect_kwargs

    def test_upstash_rediss_url_adds_ssl_cert_reqs_for_celery(self) -> None:
        upstash_url = "rediss://default:secretpw@good-otter-123.upstash.io:6379/0"
        normalized = prepare_celery_redis_url(upstash_url)
        assert "ssl_cert_reqs=CERT_REQUIRED" in normalized

        test_celery = Celery("prod_check", broker=normalized, backend=normalized)
        assert test_celery.backend is not None

    def test_production_forces_debug_mode_off(self) -> None:
        with pytest.warns(UserWarning, match="forcing debug=False"):
            cfg = Settings(
                environment="production",
                debug=True,
                secret_key="a" * 32,
                encryption_master_key="1234567890abcdef" * 4,
                allowed_origins=["https://app.example.com"],
                github_client_id=None,
                github_client_secret=None,
                google_client_id=None,
                google_client_secret=None,
            )
        assert cfg.debug is False


class TestEndpointSecurityAndTenantIsolation:
    """Verifies job polling isolation, safe error masking, and 2-user isolation."""

    @pytest.mark.asyncio
    async def test_jobs_endpoint_enforces_strict_owner_isolation(
        self,
        client: AsyncClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        user_a_id, headers_a = await _register_and_login(client, "job_a@example.com")
        _, headers_b = await _register_and_login(client, "job_b@example.com")

        fake_job_id = str(uuid.uuid4())
        fake_result = MagicMock()
        fake_result.state = "SUCCESS"
        fake_result.ready.return_value = True
        fake_result.result = {"status": "success", "doc_id": str(uuid.uuid4())}

        async def fake_cache_get(key: str) -> str | None:
            if key == f"job:owner:{fake_job_id}":
                return str(user_a_id)
            return None

        monkeypatch.setattr(
            "app.api.v1.endpoints.jobs.cache_service.get", fake_cache_get
        )

        with patch("app.api.v1.endpoints.jobs.AsyncResult", return_value=fake_result):
            res_owner = await client.get(
                f"/api/v1/jobs/{fake_job_id}", headers=headers_a
            )
            assert res_owner.status_code == 200
            assert res_owner.json()["state"] == "SUCCESS"

            res_other = await client.get(
                f"/api/v1/jobs/{fake_job_id}", headers=headers_b
            )
            assert res_other.status_code == 404

    @pytest.mark.asyncio
    async def test_rag_query_unexpected_error_never_leaks_internal_details(
        self,
        client: AsyncClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _, headers = await _register_and_login(client, "rag_err_safe@example.com")

        async def broken_execute_rag(*_args: object, **_kwargs: object) -> object:
            raise RuntimeError(
                "SECRET_INTERNAL_PG_DSN=postgresql://admin:pw@internal-host:5432"
            )

        monkeypatch.setattr(
            "app.api.v1.endpoints.rag.rag_service.execute_rag", broken_execute_rag
        )
        resp = await client.post(
            "/api/v1/rag/query",
            json={"question": "Check system behavior"},
            headers=headers,
        )
        assert resp.status_code == 500
        assert "SECRET_INTERNAL_PG_DSN" not in resp.text
        assert "postgresql://" not in resp.text

    @pytest.mark.asyncio
    async def test_multi_user_isolation_across_docs_chats_memories_search_and_oauth(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        user_a_id, headers_a = await _register_and_login(client, "iso_a@example.com")
        user_b_id, headers_b = await _register_and_login(client, "iso_b@example.com")

        # 1. Documents + Chunks isolation
        doc_a = Document(
            id=uuid.uuid4(),
            user_id=user_a_id,
            original_filename="alpha_secret.pdf",
            stored_filename="alpha_secret.pdf",
            mime_type="application/pdf",
            file_size=128,
            sha256_hash=f"sha-{uuid.uuid4().hex}",
            storage_path="/tmp/alpha_secret.pdf",
            processing_status="COMPLETED",
        )
        vec = [0.1] * settings.vector_dimension
        chunk_a = Chunk(
            id=uuid.uuid4(),
            document_id=doc_a.id,
            chunk_index=0,
            text="Confidential Alpha Project Merger Plan.",
            token_count=6,
            character_count=39,
            word_count=5,
            reading_time_estimate=1.0,
            sha256_hash=f"chk-{uuid.uuid4().hex}",
            language="en",
            embedding=vec,
        )
        db_session.add_all([doc_a, chunk_a])
        await db_session.commit()

        async def mock_embed_batch(
            _self: EmbeddingService, texts: list[str]
        ) -> list[list[float]]:
            return [vec for _ in texts]

        monkeypatch.setattr(EmbeddingService, "embed_batch", mock_embed_batch)

        docs_b = await client.get("/api/v1/documents", headers=headers_b)
        assert docs_b.status_code == 200
        assert docs_b.json() == []

        doc_b_get = await client.get(f"/api/v1/documents/{doc_a.id}", headers=headers_b)
        assert doc_b_get.status_code == 404

        search_b = await client.post(
            "/api/v1/search",
            json={"query": "Alpha Project Merger", "search_type": "hybrid"},
            headers=headers_b,
        )
        assert search_b.status_code == 200
        assert search_b.json() == []

        # 2. Chat session isolation
        sess_a = await client.post(
            "/api/v1/chat/session",
            json={"title": "Alpha Private Chat"},
            headers=headers_a,
        )
        assert sess_a.status_code == 201
        sess_a_id = sess_a.json()["id"]
        assert (
            await client.get(f"/api/v1/chat/session/{sess_a_id}", headers=headers_b)
        ).status_code == 404

        # 3. Memory isolation
        mem_a = await client.post(
            "/api/v1/memories",
            json={
                "content": "User A prefers concise technical briefs.",
                "memory_type": "preference",
            },
            headers=headers_a,
        )
        assert mem_a.status_code in (200, 201)
        mems_b = await client.get("/api/v1/memories", headers=headers_b)
        assert mems_b.status_code == 200
        assert mems_b.json()["items"] == []

        # 4. OAuth Vault isolation (GitHub + Google Drive) + Disconnect isolation
        vault = OAuthVaultService()
        await vault.store_tokens(
            db_session,
            user_a_id,
            "google_drive",
            access_token="drive-a-tok",
            refresh_token="drive-a-ref",
            scopes=["https://www.googleapis.com/auth/drive.readonly"],
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        await vault.store_tokens(
            db_session,
            user_b_id,
            "google_drive",
            access_token="drive-b-tok",
            refresh_token="drive-b-ref",
            scopes=["https://www.googleapis.com/auth/drive.readonly"],
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        await vault.store_tokens(
            db_session,
            user_a_id,
            "github",
            access_token="gh-a-tok",
            scopes=["repo"],
        )
        await db_session.commit()

        # Disconnecting User A's Drive does not affect User B's Drive
        disc_a = await client.post(
            "/api/v1/oauth/google_drive/disconnect", headers=headers_a
        )
        assert disc_a.status_code == 200
        b_conns = await client.get("/api/v1/oauth/connections", headers=headers_b)
        assert b_conns.status_code == 200
        assert b_conns.json()["total"] == 1
        assert b_conns.json()["connections"][0]["provider"] == "google_drive"
        assert b_conns.json()["connections"][0]["connection_status"] == "connected"
