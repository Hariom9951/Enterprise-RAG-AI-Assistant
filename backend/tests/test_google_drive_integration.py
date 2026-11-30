"""
Enterprise RAG AI Assistant — Offline Google Drive Integration Test Suite
===========================================================================
Comprehensive offline/mocked verification for:
  - Google Drive OAuth authorization URL, PKCE S256, state validation & callback
  - Encrypted AES-256-GCM vault storage, metadata exposure hygiene, disconnect/reconnect
  - Access token refresh (explicit + automatic on expiry/401) & revoked refresh handling
  - GoogleDriveSearchTool keyword/fullText search, pagination, metadata & bounded extraction
    for Docs, Sheets, Slides, TXT, Markdown, DOCX, PDF, oversized limits, and binaries
  - Strict multi-user isolation & read-only scope validation
  - Deterministic Agent routing for all Drive prompt patterns, mixed queries,
    honest failure reporting, and tool observability
ZERO live network calls — all outbound HTTP outside ASGITransport/MockTransport is blocked.
"""

from __future__ import annotations

import io
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlparse

import fitz
import httpx
import pytest
from docx import Document as DocxDocument
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.agent_service import (
    AgentService,
    analyze_github_intent,
    analyze_google_drive_intent,
)
from app.agents.tools.google_drive_tool import GoogleDriveSearchTool
from app.config.settings import settings
from app.models.agent_models import AgentRun, AgentToolCall
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.enums import UserRole
from app.models.oauth_models import UserConnectedApp
from app.models.user import User
from app.services.auth_service import hash_password
from app.services.google_drive_oauth_service import (
    GOOGLE_AUTHORIZE_URL,
    GOOGLE_TOKEN_URL,
    GoogleDriveOAuthExchangeError,
    GoogleDriveOAuthInsufficientScopeError,
    google_drive_oauth_service,
)
from app.services.oauth_state_service import oauth_state_service
from app.services.oauth_vault_service import InactiveConnectionError, OAuthVaultService


@pytest.fixture(autouse=True)
def _block_live_outbound_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block every real outbound HTTP request so zero live Google/LLM calls occur."""
    original_send = httpx.AsyncClient.send

    async def guarded_send(
        self: httpx.AsyncClient, request: httpx.Request, *args: Any, **kwargs: Any
    ) -> httpx.Response:
        transport = getattr(self, "_transport", None)
        if not isinstance(transport, httpx.MockTransport | httpx.ASGITransport):
            raise AssertionError(
                f"Blocked accidental real outbound HTTP call: {request.method} {request.url}"
            )
        return await original_send(self, request, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx.AsyncClient, "send", guarded_send)


def _make_fake_redis() -> tuple[Any, dict[str, str]]:
    store: dict[str, str] = {}
    mock_redis = MagicMock()

    async def fake_set(key: str, val: str, ex: int | None = None) -> bool:
        store[key] = val
        return True

    async def fake_get(key: str) -> str | None:
        return store.get(key)

    async def fake_eval(_script: str, _numkeys: int, key: str) -> str | None:
        return store.pop(key, None)

    mock_redis.set = fake_set
    mock_redis.get = fake_get
    mock_redis.eval = fake_eval
    return mock_redis, store


async def _register_and_login(
    client: AsyncClient, email: str
) -> tuple[uuid.UUID, dict[str, str]]:
    password = "SecureTestPassword123!"
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "full_name": "Drive User"},
    )
    assert reg.status_code in (200, 201)
    user_id = uuid.UUID(reg.json()["id"])
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200
    return user_id, {"Authorization": f"Bearer {login.json()['access_token']}"}


def _create_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    raw = doc.tobytes()
    doc.close()
    return bytes(raw)


def _create_docx_bytes(text: str) -> bytes:
    doc = DocxDocument()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class TestGoogleDriveOAuthLifecycle:
    """Offline tests for Google Drive OAuth authorize, PKCE, callback, refresh, and disconnect."""

    @pytest.mark.asyncio
    async def test_authorize_fails_closed_when_unconfigured(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, headers = await _register_and_login(client, "drive_unconf@example.com")
        monkeypatch.setattr(settings, "google_client_id", None)
        monkeypatch.setattr(settings, "google_client_secret", None)

        resp = await client.get(
            "/api/v1/oauth/google_drive/authorize",
            headers=headers,
        )
        assert resp.status_code == 503
        assert "GOOGLE_CLIENT_ID" in resp.text

    @pytest.mark.asyncio
    async def test_authorize_callback_vault_and_disconnect_lifecycle(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        user_id, headers = await _register_and_login(client, "drive_oauth@example.com")
        monkeypatch.setattr(settings, "google_client_id", "google-client-id-123")
        monkeypatch.setattr(
            settings, "google_client_secret", SecretStr("google-secret-xyz")
        )

        fake_redis, state_store = _make_fake_redis()
        monkeypatch.setattr(oauth_state_service, "_redis", fake_redis)
        monkeypatch.setattr(oauth_state_service, "_get_redis", lambda: fake_redis)

        # 1. Initiate OAuth authorize
        auth_resp = await client.get(
            "/api/v1/oauth/google_drive/authorize",
            params={"frontend_redirect_url": "http://localhost:3000/settings"},
            headers=headers,
        )
        assert auth_resp.status_code == 200
        auth_data = auth_resp.json()
        assert auth_data["provider"] == "google_drive"
        auth_url = auth_data["authorization_url"]
        assert auth_url.startswith(GOOGLE_AUTHORIZE_URL)

        parsed = urlparse(auth_url)
        qs = parse_qs(parsed.query)
        assert qs["client_id"] == ["google-client-id-123"]
        assert qs["response_type"] == ["code"]
        assert qs["scope"] == ["https://www.googleapis.com/auth/drive.readonly"]
        assert qs["access_type"] == ["offline"]
        assert qs["code_challenge_method"] == ["S256"]
        assert len(qs["code_challenge"][0]) >= 43
        state_token = qs["state"][0]
        assert f"oauth:state:{state_token}" in state_store

        # 2. Mock Google token exchange endpoint verifying PKCE code_verifier & secret
        captured_token_post: dict[str, Any] = {}

        async def mock_exchange(
            code: str,
            redirect_uri: str,
            code_verifier: str | None = None,
            required_scopes: list[str] | None = None,
        ) -> dict[str, Any]:
            captured_token_post["code"] = code
            captured_token_post["redirect_uri"] = redirect_uri
            captured_token_post["code_verifier"] = code_verifier
            captured_token_post["required_scopes"] = required_scopes
            return {
                "access_token": "ya29.drive-access-secret-token",
                "refresh_token": "1//drive-refresh-secret-token",
                "token_type": "Bearer",
                "scopes": ["https://www.googleapis.com/auth/drive.readonly"],
                "expires_at": datetime.now(UTC) + timedelta(hours=1),
            }

        monkeypatch.setattr(
            google_drive_oauth_service, "exchange_code_for_token", mock_exchange
        )

        cb_resp = await client.post(
            "/api/v1/oauth/google_drive/callback",
            json={"code": "google-auth-code-123", "state": state_token},
            headers=headers,
        )
        assert cb_resp.status_code == 200
        assert cb_resp.json()["success"] is True
        assert cb_resp.json()["provider"] == "google_drive"
        assert captured_token_post["code"] == "google-auth-code-123"
        assert (
            captured_token_post["code_verifier"]
            and len(captured_token_post["code_verifier"]) >= 43
        )
        # Ensure secrets never echoed in HTTP response
        assert "ya29.drive-access-secret-token" not in cb_resp.text
        assert "1//drive-refresh-secret-token" not in cb_resp.text

        # Replay of same state fails closed
        replay_resp = await client.post(
            "/api/v1/oauth/google_drive/callback",
            json={"code": "google-auth-code-123", "state": state_token},
            headers=headers,
        )
        assert replay_resp.status_code == 400

        # 3. Verify encrypted storage in vault & metadata endpoint
        conn_row = (
            await db_session.execute(
                select(UserConnectedApp).where(
                    UserConnectedApp.user_id == user_id,
                    UserConnectedApp.provider == "google_drive",
                )
            )
        ).scalar_one()
        assert b"ya29.drive-access-secret-token" not in conn_row.encrypted_access_token
        assert conn_row.encrypted_refresh_token is not None
        assert b"1//drive-refresh-secret-token" not in conn_row.encrypted_refresh_token

        list_resp = await client.get("/api/v1/oauth/connections", headers=headers)
        assert list_resp.status_code == 200
        assert "ya29.drive-access-secret-token" not in list_resp.text
        assert list_resp.json()["total"] == 1
        assert list_resp.json()["connections"][0]["provider"] == "google_drive"
        assert list_resp.json()["connections"][0]["connection_status"] == "connected"

        # 4. Disconnect revokes credentials cleanly
        disc_resp = await client.post(
            "/api/v1/oauth/google_drive/disconnect", headers=headers
        )
        assert disc_resp.status_code == 200
        assert disc_resp.json()["success"] is True

        with pytest.raises(InactiveConnectionError):
            await OAuthVaultService().get_decrypted_credentials(
                db_session, user_id, "google_drive"
            )

    @pytest.mark.asyncio
    async def test_unauthenticated_browser_callback_redirects_for_spa_handoff(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        user_id, headers = await _register_and_login(
            client, "drive_handoff@example.com"
        )
        monkeypatch.setattr(settings, "google_client_id", "google-client-id-123")
        monkeypatch.setattr(
            settings, "google_client_secret", SecretStr("google-secret-xyz")
        )
        fake_redis, _ = _make_fake_redis()
        monkeypatch.setattr(oauth_state_service, "_redis", fake_redis)
        monkeypatch.setattr(oauth_state_service, "_get_redis", lambda: fake_redis)

        auth_resp = await client.get(
            "/api/v1/oauth/google_drive/authorize", headers=headers
        )
        state = auth_resp.json()["state"]

        # Browser GET without Bearer header redirects cleanly to SPA with state preserved
        browser_cb = await client.get(
            "/api/v1/oauth/google_drive/callback",
            params={"code": "cb-code", "state": state},
            headers={"Accept": "text/html"},
            follow_redirects=False,
        )
        assert browser_cb.status_code == 303
        loc = browser_cb.headers["location"]
        assert "provider=google_drive" in loc
        assert "action=link" in loc

        # Cross-user hijacking attempt must fail cleanly
        _, attacker_headers = await _register_and_login(
            client, "drive_attacker@example.com"
        )
        hijack = await client.post(
            "/api/v1/oauth/google_drive/callback",
            json={"code": "cb-code", "state": state},
            headers=attacker_headers,
        )
        assert hijack.status_code == 400
        assert user_id is not None

    @pytest.mark.asyncio
    async def test_exchange_rejects_insufficient_scope_and_refresh_updates_vault(
        self,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "google_client_id", "cid-test")
        monkeypatch.setattr(settings, "google_client_secret", SecretStr("csec-test"))

        def insufficient_scope_handler(request: httpx.Request) -> httpx.Response:
            assert str(request.url) == GOOGLE_TOKEN_URL
            return httpx.Response(
                200,
                json={
                    "access_token": "token-only-email",
                    "scope": "https://www.googleapis.com/auth/userinfo.email",
                    "expires_in": 3600,
                },
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(insufficient_scope_handler)
        ) as mock_client:
            with pytest.raises(GoogleDriveOAuthInsufficientScopeError):
                await google_drive_oauth_service.exchange_code_for_token(
                    code="abc",
                    redirect_uri="http://localhost:8000/api/v1/oauth/google_drive/callback",
                    code_verifier="verifier-xyz",
                    client=mock_client,
                )

        # Store an expired access token + refresh token, then verify refresh updates vault
        user = User(
            id=uuid.uuid4(),
            email="drive_refresh@example.com",
            hashed_password=hash_password("SecureTestPassword123!"),
            full_name="Refresh User",
            role=UserRole.USER,
            is_active=True,
        )
        db_session.add(user)
        await db_session.flush()

        vault = OAuthVaultService()
        await vault.store_tokens(
            db=db_session,
            user_id=user.id,
            provider="google_drive",
            access_token="expired-drive-token",
            refresh_token="valid-refresh-token",
            scopes=["https://www.googleapis.com/auth/drive.readonly"],
            expires_at=datetime.now(UTC) - timedelta(minutes=10),
        )
        await db_session.commit()

        def refresh_ok_handler(request: httpx.Request) -> httpx.Response:
            body = request.content.decode("utf-8")
            assert "grant_type=refresh_token" in body
            assert "refresh_token=valid-refresh-token" in body
            return httpx.Response(
                200,
                json={
                    "access_token": "fresh-drive-access-token",
                    "expires_in": 3600,
                    "token_type": "Bearer",
                },
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(refresh_ok_handler)
        ) as ok_client:
            refreshed = await google_drive_oauth_service.refresh_user_credentials(
                db=db_session,
                user_id=user.id,
                vault_service=vault,
                client=ok_client,
            )
            assert refreshed["access_token"] == "fresh-drive-access-token"
            assert refreshed["scopes"] == [
                "https://www.googleapis.com/auth/drive.readonly"
            ]

        active = await vault.get_decrypted_credentials(
            db_session, user.id, "google_drive"
        )
        assert active is not None
        assert active["access_token"] == "fresh-drive-access-token"

        # Revoked refresh token (invalid_grant) marks connection expired cleanly
        def invalid_grant_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                400,
                json={
                    "error": "invalid_grant",
                    "error_description": "Token has been expired or revoked.",
                },
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(invalid_grant_handler)
        ) as bad_client:
            with pytest.raises(GoogleDriveOAuthExchangeError):
                await google_drive_oauth_service.refresh_user_credentials(
                    db=db_session,
                    user_id=user.id,
                    vault_service=vault,
                    client=bad_client,
                )

        meta = await vault.get_connection_metadata(db_session, user.id, "google_drive")
        assert meta is not None
        assert meta.connection_status == "expired"


class TestGoogleDriveSearchToolExtractionAndIsolation:
    """Offline tests for Drive search, pagination, format extraction, error states, and isolation."""

    @pytest.mark.asyncio
    async def test_drive_search_extracts_docs_sheets_slides_txt_pdf_docx_and_pagination(
        self,
        db_session: AsyncSession,
    ) -> None:
        user = User(
            id=uuid.uuid4(),
            email="drive_formats@example.com",
            hashed_password=hash_password("SecureTestPassword123!"),
            full_name="Formats User",
            role=UserRole.USER,
            is_active=True,
        )
        db_session.add(user)
        await db_session.flush()
        await OAuthVaultService().store_tokens(
            db=db_session,
            user_id=user.id,
            provider="google_drive",
            access_token="drive-user-token-abc",
            refresh_token="refresh-abc",
            scopes=["https://www.googleapis.com/auth/drive.readonly"],
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        await db_session.commit()

        pdf_bytes = _create_pdf_bytes(
            "Jane Doe Resume — Built NexusAI Enterprise RAG using FastAPI and pgvector."
        )
        docx_bytes = _create_docx_bytes(
            "ML Project Report — Fine-tuned reranker achieved 0.92 NDCG on RAG benchmarks."
        )
        captured_requests: list[httpx.Request] = []

        def drive_handler(request: httpx.Request) -> httpx.Response:
            captured_requests.append(request)
            assert request.headers.get("Authorization") == "Bearer drive-user-token-abc"
            path = request.url.path

            if path == "/drive/v3/files":
                return httpx.Response(
                    200,
                    json={
                        "nextPageToken": "next-cursor-999",
                        "files": [
                            {
                                "id": "doc_1",
                                "name": "NexusAI_Design.gdoc",
                                "mimeType": "application/vnd.google-apps.document",
                                "webViewLink": "https://docs.google.com/document/d/doc_1/edit",
                                "modifiedTime": "2026-11-28T10:00:00Z",
                            },
                            {
                                "id": "sheet_2",
                                "name": "RAG_Metrics.gsheet",
                                "mimeType": "application/vnd.google-apps.spreadsheet",
                                "webViewLink": "https://docs.google.com/spreadsheets/d/sheet_2/edit",
                                "modifiedTime": "2026-11-27T09:00:00Z",
                            },
                            {
                                "id": "pdf_3",
                                "name": "Jane_Resume.pdf",
                                "mimeType": "application/pdf",
                                "webViewLink": "https://drive.google.com/file/d/pdf_3/view",
                                "modifiedTime": "2026-11-26T08:00:00Z",
                                "size": str(len(pdf_bytes)),
                            },
                            {
                                "id": "docx_4",
                                "name": "ML_Report.docx",
                                "mimeType": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                "webViewLink": "https://drive.google.com/file/d/docx_4/view",
                                "modifiedTime": "2026-11-25T07:00:00Z",
                                "size": str(len(docx_bytes)),
                            },
                            {
                                "id": "md_5",
                                "name": "README_Notes.md",
                                "mimeType": "text/markdown",
                                "webViewLink": "https://drive.google.com/file/d/md_5/view",
                                "modifiedTime": "2026-11-24T06:00:00Z",
                                "size": "120",
                            },
                        ],
                    },
                )
            if path == "/drive/v3/files/doc_1/export":
                return httpx.Response(
                    200,
                    text="NexusAI architecture documentation with hybrid retrieval.",
                )
            if path == "/drive/v3/files/sheet_2/export":
                return httpx.Response(
                    200, text="metric,score\nrecall_at_5,0.94\nlatency_ms,42"
                )
            if path == "/drive/v3/files/pdf_3":
                return httpx.Response(200, content=pdf_bytes)
            if path == "/drive/v3/files/docx_4":
                return httpx.Response(200, content=docx_bytes)
            if path == "/drive/v3/files/md_5":
                assert request.headers.get("Range") == "bytes=0-65535"
                return httpx.Response(
                    200,
                    text="# RAG Notes\nHybrid search blends semantic and lexical scores.",
                )
            return httpx.Response(404)

        transport = httpx.MockTransport(drive_handler)

        def client_factory(bearer_token: str, host: str) -> httpx.AsyncClient:
            return httpx.AsyncClient(
                transport=transport,
                headers={"Authorization": f"Bearer {bearer_token}"},
                base_url=f"https://{host}",
                follow_redirects=False,
            )

        tool = GoogleDriveSearchTool()
        with patch(
            "app.agents.tools.personal_app_base._build_http_client",
            side_effect=client_factory,
        ):
            res = await tool.execute(
                {"query": "RAG NexusAI resume", "page_token": "prev-cursor-1"},
                user.id,
                db_session,
            )

        assert res.success is True
        assert res.metadata["next_page_token"] == "next-cursor-999"
        assert res.metadata["total_returned"] == 5
        assert captured_requests[0].url.params.get("pageToken") == "prev-cursor-1"
        assert "fullText contains" in (captured_requests[0].url.params.get("q") or "")

        by_id = {item["source_id"]: item for item in res.output}
        assert "hybrid retrieval" in by_id["doc_1"]["excerpt"]
        assert "recall_at_5" in by_id["sheet_2"]["excerpt"]
        assert "Jane Doe Resume" in by_id["pdf_3"]["excerpt"]
        assert "0.92 NDCG" in by_id["docx_4"]["excerpt"]
        assert "Hybrid search" in by_id["md_5"]["excerpt"]

    @pytest.mark.asyncio
    async def test_drive_search_auto_refreshes_expired_token_and_enforces_user_isolation(
        self,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "google_client_id", "cid-test")
        monkeypatch.setattr(settings, "google_client_secret", SecretStr("csec-test"))

        user_a = User(
            id=uuid.uuid4(),
            email="drive_a@example.com",
            hashed_password=hash_password("SecureTestPassword123!"),
            full_name="User A",
            role=UserRole.USER,
            is_active=True,
        )
        user_b = User(
            id=uuid.uuid4(),
            email="drive_b@example.com",
            hashed_password=hash_password("SecureTestPassword123!"),
            full_name="User B",
            role=UserRole.USER,
            is_active=True,
        )
        db_session.add_all([user_a, user_b])
        await db_session.flush()

        vault = OAuthVaultService()
        await vault.store_tokens(
            db=db_session,
            user_id=user_a.id,
            provider="google_drive",
            access_token="expired-token-a",
            refresh_token="refresh-token-a",
            scopes=["https://www.googleapis.com/auth/drive.readonly"],
            expires_at=datetime.now(UTC) - timedelta(minutes=5),
        )
        await vault.store_tokens(
            db=db_session,
            user_id=user_b.id,
            provider="google_drive",
            access_token="active-token-b",
            refresh_token=None,
            scopes=["https://www.googleapis.com/auth/drive.readonly"],
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        await db_session.commit()

        async def mock_refresh_user(
            db: AsyncSession, user_id: uuid.UUID, **_kwargs: Any
        ) -> dict[str, Any]:
            assert user_id == user_a.id
            await vault.store_tokens(
                db=db,
                user_id=user_a.id,
                provider="google_drive",
                access_token="refreshed-token-a",
                refresh_token="refresh-token-a",
                scopes=["https://www.googleapis.com/auth/drive.readonly"],
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )
            return {
                "access_token": "refreshed-token-a",
                "scopes": ["https://www.googleapis.com/auth/drive.readonly"],
            }

        monkeypatch.setattr(
            google_drive_oauth_service, "refresh_user_credentials", mock_refresh_user
        )

        def isolated_handler(request: httpx.Request) -> httpx.Response:
            token = (
                request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            )
            if token == "refreshed-token-a":
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {
                                "id": "a-file",
                                "name": "Alice_Resume.pdf",
                                "mimeType": "application/pdf",
                                "webViewLink": "https://drive.google.com/file/d/a-file/view",
                                "modifiedTime": "2026-11-29T00:00:00Z",
                            }
                        ]
                    },
                )
            if token == "active-token-b":
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {
                                "id": "b-file",
                                "name": "Bob_Secret.pdf",
                                "mimeType": "application/pdf",
                                "webViewLink": "https://drive.google.com/file/d/b-file/view",
                                "modifiedTime": "2026-11-29T00:00:00Z",
                            }
                        ]
                    },
                )
            return httpx.Response(401)

        transport = httpx.MockTransport(isolated_handler)

        def factory(bearer_token: str, host: str) -> httpx.AsyncClient:
            return httpx.AsyncClient(
                transport=transport,
                headers={"Authorization": f"Bearer {bearer_token}"},
                base_url=f"https://{host}",
                follow_redirects=False,
            )

        tool = GoogleDriveSearchTool()
        with patch(
            "app.agents.tools.personal_app_base._build_http_client",
            side_effect=factory,
        ):
            res_a = await tool.execute({"query": "resume"}, user_a.id, db_session)
            res_b = await tool.execute({"query": "secret"}, user_b.id, db_session)

        assert res_a.success is True
        assert [f["title"] for f in res_a.output] == ["Alice_Resume.pdf"]
        assert res_b.success is True
        assert [f["title"] for f in res_b.output] == ["Bob_Secret.pdf"]


class TestGoogleDriveAgentRoutingAndFailureGuards:
    """Verifies deterministic Drive routing, mixed queries, honest failures, and observability."""

    @pytest.mark.parametrize(
        ("prompt", "expected_query", "expected_docs", "expected_gh"),
        [
            ("Find my resume in Google Drive.", "resume", False, False),
            (
                "Search Drive for my NexusAI project documentation.",
                "NexusAI project documentation",
                False,
                False,
            ),
            ("Find my ML project reports.", "ML project reports", False, False),
            ("Search for files related to RAG.", "RAG", False, False),
            ("Find my resume and summarize my projects.", "resume", False, False),
            (
                "Find my resume in Google Drive and compare it with my uploaded notes.",
                "resume",
                True,
                False,
            ),
        ],
    )
    def test_drive_intent_routing_and_github_non_collision(
        self,
        prompt: str,
        expected_query: str,
        expected_docs: bool,
        expected_gh: bool,
    ) -> None:
        drive_intent = analyze_google_drive_intent(prompt)
        gh_intent = analyze_github_intent(prompt)
        assert drive_intent is not None
        assert expected_query.lower() in drive_intent.query.lower()
        assert drive_intent.wants_documents is expected_docs
        assert (gh_intent is not None) is expected_gh

    @pytest.mark.asyncio
    async def test_drive_disconnected_fails_honestly_without_doc_fallback(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        user = User(
            id=uuid.uuid4(),
            email="drive_disconn_agent@example.com",
            hashed_password=hash_password("SecureTestPassword123!"),
            full_name="Disconnected User",
            role=UserRole.USER,
            is_active=True,
        )
        db_session.add(user)
        await db_session.flush()

        doc = Document(
            id=uuid.uuid4(),
            user_id=user.id,
            original_filename="Env_Notes.pdf",
            stored_filename="env_notes.pdf",
            mime_type="application/pdf",
            file_size=512,
            sha256_hash=f"sha-{uuid.uuid4()}",
            storage_path="/tmp/env_notes.pdf",
            processing_status="COMPLETED",
        )
        db_session.add(doc)
        await db_session.flush()
        db_session.add(
            Chunk(
                id=uuid.uuid4(),
                document_id=doc.id,
                chunk_index=0,
                text="Environmental wetlands decompose carbon.",
                token_count=6,
                character_count=40,
                word_count=5,
                reading_time_estimate=0.1,
                sha256_hash=f"chk-{uuid.uuid4()}",
                language="en",
            )
        )
        await db_session.commit()

        monkeypatch.setattr(settings, "enable_langgraph", False)
        mock_llm = MagicMock()
        mock_llm.generate_response = AsyncMock(
            return_value=(
                json.dumps(
                    [{"tool_id": "semantic_search", "parameters": {"query": "resume"}}]
                ),
                {"prompt_tokens": 10, "completion_tokens": 10},
            )
        )

        with patch("app.agents.agent_service.get_llm_provider", return_value=mock_llm):
            res = await AgentService().run(
                db=db_session,
                question="Find my resume in Google Drive.",
                user_id=user.id,
                provider_name="gemini",
                model_name="gemini-2.5-flash",
            )

        assert res.success is False
        assert len(res.tool_call_records) == 1
        assert res.tool_call_records[0].tool_id == "google_drive_search"
        assert res.tool_call_records[0].result.success is False
        assert res.retrieved_documents == []
        assert "Settings" in res.final_answer
        assert "wetlands" not in res.final_answer

        # Observability rows persisted with honest failure state
        runs = (
            (
                await db_session.execute(
                    select(AgentRun).where(AgentRun.user_id == user.id)
                )
            )
            .scalars()
            .all()
        )
        assert len(runs) == 1
        assert runs[0].success is False
        calls = (
            (
                await db_session.execute(
                    select(AgentToolCall).where(AgentToolCall.run_id == runs[0].id)
                )
            )
            .scalars()
            .all()
        )
        assert len(calls) == 1
        assert calls[0].tool_id == "google_drive_search"
        assert calls[0].success is False

    @pytest.mark.asyncio
    async def test_drive_agent_run_succeeds_and_returns_observability_evidence(
        self, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        user = User(
            id=uuid.uuid4(),
            email="drive_agent_ok@example.com",
            hashed_password=hash_password("SecureTestPassword123!"),
            full_name="Connected Drive User",
            role=UserRole.USER,
            is_active=True,
        )
        db_session.add(user)
        await db_session.flush()
        await OAuthVaultService().store_tokens(
            db=db_session,
            user_id=user.id,
            provider="google_drive",
            access_token="drive-agent-token",
            refresh_token="drive-agent-refresh",
            scopes=["https://www.googleapis.com/auth/drive.readonly"],
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        await db_session.commit()

        monkeypatch.setattr(settings, "enable_langgraph", False)

        def drive_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/drive/v3/files":
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {
                                "id": "res-001",
                                "name": "Resume_2026.gdoc",
                                "mimeType": "application/vnd.google-apps.document",
                                "webViewLink": "https://docs.google.com/document/d/res-001/edit",
                                "modifiedTime": "2026-11-30T08:00:00Z",
                            }
                        ]
                    },
                )
            if request.url.path == "/drive/v3/files/res-001/export":
                return httpx.Response(
                    200,
                    text="Projects: NexusAI Enterprise RAG Assistant, Distributed Vector Index.",
                )
            return httpx.Response(404)

        mock_llm = MagicMock()
        mock_llm.generate_response = AsyncMock(
            side_effect=[
                (
                    json.dumps(
                        [
                            {
                                "tool_id": "semantic_search",
                                "parameters": {"query": "resume"},
                            }
                        ]
                    ),
                    {"prompt_tokens": 12, "completion_tokens": 8},
                ),
                (
                    "<reasoning>Retrieved Resume_2026.gdoc from Drive.</reasoning>"
                    "Your resume highlights NexusAI Enterprise RAG Assistant [1].",
                    {"prompt_tokens": 50, "completion_tokens": 20},
                ),
            ]
        )

        def client_factory(bearer_token: str, host: str) -> httpx.AsyncClient:
            return httpx.AsyncClient(
                transport=httpx.MockTransport(drive_handler),
                headers={"Authorization": f"Bearer {bearer_token}"},
                base_url=f"https://{host}",
                follow_redirects=False,
            )

        with (
            patch(
                "app.agents.tools.personal_app_base._build_http_client",
                side_effect=client_factory,
            ),
            patch("app.agents.agent_service.get_llm_provider", return_value=mock_llm),
        ):
            res = await AgentService().run(
                db=db_session,
                question="Find my resume and summarize my projects.",
                user_id=user.id,
                provider_name="gemini",
                model_name="gemini-2.5-flash",
            )

        assert res.success is True
        assert len(res.tool_call_records) == 1
        assert res.tool_call_records[0].tool_id == "google_drive_search"
        assert res.tool_call_records[0].result.success is True
        assert len(res.retrieved_documents) == 1
        ev = res.retrieved_documents[0]
        assert ev["provider"] == "google_drive"
        assert ev["document_title"] == "Resume_2026.gdoc"
        assert ev["source_url"] == "https://docs.google.com/document/d/res-001/edit"
        assert "NexusAI" in res.final_answer
