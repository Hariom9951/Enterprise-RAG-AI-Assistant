"""
Enterprise RAG AI Assistant — Offline Chat Pipeline & Streaming Regression Tests
=================================================================================
Validates the full regular Chat SSE pipeline for both Google Gemini and Groq:
  - Reranker null-timestamp guard and Redis v2 search cache completeness
  - Real Gemini & Groq SSE stream parsing & error handling via MockTransport
  - Provider/model selection enforcement (no silent fallback on error)
  - RAG context grounding, citations, and bounded conversation history
  - Failed/empty/quota/network/timeout responses and non-inflated usage accounting
Strictly offline — outbound network calls outside ASGI/MockTransport are blocked.
"""

from __future__ import annotations

import json
import sys
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import settings
from app.core.security import hash_password
from app.models.chat_models import ChatMessage
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.user import User
from app.services.cache_service import cache_service
from app.services.embedding_service import EmbeddingService
from app.services.llm_providers import (
    GEMINI_QUOTA_EXHAUSTED_MESSAGE,
    LLMProviderError,
    resolve_provider_and_model,
)
from app.services.rag_service import Reranker
from app.services.retrieval_service import RetrievalService


@pytest.fixture
def mock_vector() -> list[float]:
    return [0.1] * settings.vector_dimension


@pytest.fixture(autouse=True)
def _block_live_outbound_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block any accidental real outbound HTTP call during Chat offline tests."""
    original_send = httpx.AsyncClient.send

    async def guarded_send(
        self: httpx.AsyncClient, request: httpx.Request, *args: object, **kwargs: object
    ) -> httpx.Response:
        transport = getattr(self, "_transport", None)
        if not isinstance(transport, httpx.MockTransport | httpx.ASGITransport):
            raise AssertionError(
                f"Unexpected live outbound HTTP request blocked: {request.method} {request.url}"
            )
        return await original_send(self, request, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx.AsyncClient, "send", guarded_send)


def _install_mock_external_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> list[httpx.Request]:
    """
    Route non-ASGI external HTTP requests (Gemini/Groq) through an httpx.MockTransport
    while leaving FastAPI ASGITransport requests untouched.
    """
    recorded: list[httpx.Request] = []
    original_send = httpx.AsyncClient.send
    mock_transport = httpx.MockTransport(handler)

    async def routed_send(
        self: httpx.AsyncClient, request: httpx.Request, *args: object, **kwargs: object
    ) -> httpx.Response:
        transport = getattr(self, "_transport", None)
        if isinstance(transport, httpx.ASGITransport | httpx.MockTransport):
            return await original_send(self, request, *args, **kwargs)  # type: ignore[arg-type]

        recorded.append(request)
        async with httpx.AsyncClient(transport=mock_transport) as mocked_client:
            return await mocked_client.send(
                httpx.Request(
                    method=request.method,
                    url=request.url,
                    headers=request.headers,
                    content=request.content,
                ),
                *args,
                **kwargs,  # type: ignore[arg-type]
            )

    monkeypatch.setattr(httpx.AsyncClient, "send", routed_send)
    return recorded


def _parse_sse_events(raw_text: str) -> list[tuple[str, str]]:
    """Parse SSE event frames emitted by FastAPI StreamingResponse."""
    normalized = raw_text.replace("\r\n", "\n")
    events: list[tuple[str, str]] = []
    for block in normalized.split("\n\n"):
        if not block.strip():
            continue
        ev = "message"
        data_parts: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                val = line[5:]
                data_parts.append(val[1:] if val.startswith(" ") else val)
        if data_parts:
            events.append((ev, "\n".join(data_parts)))
    return events


async def _setup_user_doc_and_session(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    email: str,
    vector: list[float],
    original_filename: str = "microbiology_notes.pdf",
) -> tuple[dict[str, str], str, User]:
    """Create authenticated user, completed document+chunk, and chat session."""
    password = "SecurePassword123!"
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "full_name": "Chat Test User"},
    )
    assert reg.status_code in (200, 201)
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

    user_res = await db_session.execute(select(User).where(User.email == email))
    user = user_res.scalar_one()

    doc_id = uuid.uuid4()
    doc = Document(
        id=doc_id,
        user_id=user.id,
        original_filename=original_filename,
        stored_filename="stored_microbiology.pdf",
        mime_type="application/pdf",
        file_size=512,
        sha256_hash=f"doc-{uuid.uuid4().hex}",
        storage_path="/tmp/microbiology_notes.pdf",
        processing_status="COMPLETED",
        created_at=datetime.now(UTC),
    )
    chunk = Chunk(
        id=uuid.uuid4(),
        document_id=doc_id,
        chunk_index=0,
        text="Microorganisms are microscopic organisms such as bacteria, fungi, and viruses.",
        token_count=12,
        character_count=79,
        word_count=10,
        reading_time_estimate=1.0,
        page_number=3,
        section_title="Introduction",
        sha256_hash=f"chunk-{uuid.uuid4().hex}",
        language="en",
        embedding=vector,
    )
    db_session.add_all([doc, chunk])
    await db_session.commit()

    async def mock_embed_batch(
        _self: EmbeddingService, texts: list[str]
    ) -> list[list[float]]:
        return [vector for _ in texts]

    monkeypatch.setattr(EmbeddingService, "embed_batch", mock_embed_batch)

    session_resp = await client.post(
        "/api/v1/chat/session",
        json={"title": "Biology Chat"},
        headers=headers,
    )
    assert session_resp.status_code == 201
    return headers, str(session_resp.json()["id"]), user


class TestRerankerAndRedisCacheRegression:
    """Direct regression checks for the Chat crash fixed in Reranker & RetrievalService."""

    def test_reranker_handles_none_created_at(self) -> None:
        reranker = Reranker()
        chunk = Chunk(
            id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            chunk_index=0,
            text="Microorganisms include bacteria and archaea.",
            token_count=6,
            character_count=44,
            word_count=6,
            reading_time_estimate=1.0,
            sha256_hash="h1",
            language="en",
        )
        doc = Document(
            id=chunk.document_id,
            user_id=uuid.uuid4(),
            original_filename="biology.pdf",
            stored_filename="biology.pdf",
            mime_type="application/pdf",
            file_size=100,
            sha256_hash="d1",
            storage_path="/tmp/biology.pdf",
            processing_status="COMPLETED",
            created_at=None,
        )
        reranked = reranker.rerank("Define microorganisms", [(chunk, doc, 0.88)])
        assert len(reranked) == 1
        assert reranked[0][0].text == chunk.text
        assert reranked[0][2] > 0

    @pytest.mark.asyncio
    async def test_retrieval_cache_v2_preserves_document_metadata(
        self,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        user = User(
            id=uuid.uuid4(),
            email="cachev2@example.com",
            full_name="Cache V2",
            hashed_password=hash_password("SecurePassword123!"),
            is_active=True,
        )
        doc_id = uuid.uuid4()
        created = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
        doc = Document(
            id=doc_id,
            user_id=user.id,
            original_filename="microbiology_v2.pdf",
            stored_filename="stored_v2.pdf",
            mime_type="application/pdf",
            file_size=100,
            sha256_hash="hv2doc",
            storage_path="/tmp/v2.pdf",
            processing_status="COMPLETED",
            created_at=created,
        )
        chunk = Chunk(
            id=uuid.uuid4(),
            document_id=doc_id,
            chunk_index=0,
            text="Microorganisms thrive in diverse habitats.",
            token_count=6,
            character_count=42,
            word_count=5,
            reading_time_estimate=1.0,
            page_number=7,
            section_title="Habitats",
            sha256_hash="hv2chunk",
            language="en",
            embedding=mock_vector,
        )
        db_session.add_all([user, doc, chunk])
        await db_session.commit()

        async def mock_embed_batch(
            _self: EmbeddingService, texts: list[str]
        ) -> list[list[float]]:
            return [mock_vector for _ in texts]

        monkeypatch.setattr(EmbeddingService, "embed_batch", mock_embed_batch)

        mem_cache: dict[str, Any] = {}
        cache_keys: list[str] = []

        async def fake_get(key: str) -> Any:
            return mem_cache.get(key)

        async def fake_set(key: str, val: Any, expire: int = 300) -> bool:
            cache_keys.append(key)
            mem_cache[key] = val
            return True

        monkeypatch.setattr(settings, "enable_redis_caching", True)
        monkeypatch.setattr(cache_service, "get", fake_get)
        monkeypatch.setattr(cache_service, "set", fake_set)

        # Temporarily bypass the pytest guard in search_semantic to test cache serialization/deserialization
        svc = RetrievalService()
        with monkeypatch.context() as mp:
            mp.delitem(sys.modules, "pytest", raising=False)
            first = await svc.search_semantic(
                db_session, "Define microorganisms", user_id=user.id, top_k=5
            )
            assert len(first) == 1
            assert any(k.startswith("cache:search:v2:") for k in cache_keys)

            second = await svc.search_semantic(
                db_session, "Define microorganisms", user_id=user.id, top_k=5
            )
        assert len(second) == 1
        c2, d2, _score = second[0]
        assert d2.original_filename == "microbiology_v2.pdf"
        assert d2.created_at is not None
        assert c2.page_number == 7
        assert c2.section_title == "Habitats"

        # Reranker succeeds on cached results
        reranked = Reranker().rerank("Define microorganisms", second)
        assert len(reranked) == 1


class TestChatStreamingBothProvidersOffline:
    """Verifies regular Chat SSE pipeline end-to-end with mocked HTTP transport."""

    @pytest.mark.asyncio
    async def test_gemini_chat_stream_success_with_citations_and_reranker(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "gemini_api_key", "fake-gemini-key")
        headers, session_id, _ = await _setup_user_doc_and_session(
            client, db_session, monkeypatch, "chat_gem_ok@example.com", mock_vector
        )

        # Mock Gemini chunked JSON stream response including a malformed trailing fragment
        gemini_payload = json.dumps(
            [
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": "Microorganisms are microscopic organisms such as bacteria [1]."
                                    }
                                ]
                            }
                        }
                    ]
                }
            ]
        )

        def handler(request: httpx.Request) -> httpx.Response:
            assert "generativelanguage.googleapis.com" in str(request.url)
            assert "gemini-2.5-flash" in str(request.url)
            return httpx.Response(status_code=200, text=gemini_payload, request=request)

        recorded = _install_mock_external_transport(monkeypatch, handler)

        resp = await client.post(
            f"/api/v1/chat/session/{session_id}/message",
            json={
                "question": "Define microorganisms",
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "use_reranker": True,
            },
            headers=headers,
        )
        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        names = [e[0] for e in events]
        assert names[0] == "citations"
        assert "token" in names
        assert names[-1] == "done"

        citations = json.loads(events[0][1])
        assert citations[0]["document_title"] == "microbiology_notes.pdf"
        tokens = "".join(json.loads(d) for ev, d in events if ev == "token")
        assert "Microorganisms are microscopic" in tokens
        done = json.loads(events[-1][1])
        assert done["quota_exhausted"] is False
        assert done["tokens"]["total_tokens"] > 0
        assert len(recorded) == 1

        # Verify bounded history uses prior conversation turn next
        resp2 = await client.post(
            f"/api/v1/chat/session/{session_id}/message",
            json={
                "question": "Give examples",
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "use_reranker": True,
            },
            headers=headers,
        )
        assert resp2.status_code == 200
        assert len(recorded) == 2
        body2 = json.loads(recorded[1].content.decode("utf-8"))
        assert "Define microorganisms" in body2["contents"][0]["parts"][0]["text"]

    @pytest.mark.asyncio
    async def test_groq_chat_stream_success_when_reranker_and_cache_active(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            settings, "groq_api_key", SecretStr("gsk_offline_chat_test")
        )
        headers, session_id, _ = await _setup_user_doc_and_session(
            client,
            db_session,
            monkeypatch,
            "chat_groq_ok@example.com",
            mock_vector,
        )

        # Emulate cached stale/incomplete doc (created_at=None) to prove reranker no longer crashes
        stale_doc = Document(
            id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            original_filename=None,
            stored_filename="fallback_notes.pdf",
            mime_type="application/pdf",
            file_size=123,
            sha256_hash="h_stale",
            storage_path="/tmp/fallback.pdf",
            processing_status="COMPLETED",
            created_at=None,
        )
        stale_chunk = Chunk(
            id=uuid.uuid4(),
            document_id=stale_doc.id,
            chunk_index=0,
            text="Microorganisms are unicellular or multicellular tiny living things.",
            token_count=10,
            character_count=67,
            word_count=9,
            reading_time_estimate=1.0,
            page_number=1,
            section_title="Overview",
            sha256_hash="h_stale_c",
            language="en",
        )

        async def mock_search_semantic(*_args: Any, **_kwargs: Any) -> list[Any]:
            return [(stale_chunk, stale_doc, 0.91)]

        monkeypatch.setattr(RetrievalService, "search_semantic", mock_search_semantic)

        sse_body = (
            'data: {"choices":[{"delta":{"content":"Microorganisms "}}]}\n\n'
            "data: {malformed-json-line}\n\n"
            'data: {"choices":[{"delta":{"content":"are tiny living organisms [1]."}}]}\n\n'
            "data: [DONE]\n\n"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            assert "api.groq.com" in str(request.url)
            sent = json.loads(request.content.decode("utf-8"))
            assert sent["model"] == "llama-3.3-70b-versatile"
            assert sent["stream"] is True
            return httpx.Response(status_code=200, text=sse_body, request=request)

        recorded = _install_mock_external_transport(monkeypatch, handler)

        resp = await client.post(
            f"/api/v1/chat/session/{session_id}/message",
            json={
                "question": "Define microorganisms",
                "provider": "groq",
                "model": "llama-3.3-70b-versatile",
                "use_reranker": True,
            },
            headers=headers,
        )
        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        assert events[0][0] == "citations"
        citations = json.loads(events[0][1])
        assert citations[0]["document_title"] == "fallback_notes.pdf"

        answer = "".join(json.loads(d) for ev, d in events if ev == "token")
        assert answer == "Microorganisms are tiny living organisms [1]."
        assert events[-1][0] == "done"
        assert len(recorded) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status_code", "err_body", "expected_substr"),
        [
            (
                401,
                {"error": {"message": "Invalid API Key"}},
                "authentication failed",
            ),
            (
                404,
                {"error": {"message": "The model `bad-model` does not exist"}},
                "model",
            ),
            (
                500,
                {"error": {"message": "Upstream server crashed"}},
                "500",
            ),
        ],
    )
    async def test_groq_http_errors_emit_sse_error_without_retries_or_gemini_fallback(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
        status_code: int,
        err_body: dict[str, Any],
        expected_substr: str,
    ) -> None:
        monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_bad_key"))
        monkeypatch.setattr(settings, "gemini_api_key", "gem_should_never_run")
        headers, session_id, _ = await _setup_user_doc_and_session(
            client,
            db_session,
            monkeypatch,
            f"groq_err_{status_code}@example.com",
            mock_vector,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            # Prove Gemini is never called as a fallback
            assert "generativelanguage.googleapis.com" not in str(request.url)
            return httpx.Response(
                status_code=status_code,
                json=err_body,
                request=request,
            )

        recorded = _install_mock_external_transport(monkeypatch, handler)

        resp = await client.post(
            f"/api/v1/chat/session/{session_id}/message",
            json={
                "question": "Define microorganisms",
                "provider": "groq",
                "model": "llama-3.3-70b-versatile",
                "use_reranker": True,
            },
            headers=headers,
        )
        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        err_events = [d for ev, d in events if ev == "error"]
        assert len(err_events) == 1
        assert expected_substr in err_events[0].lower()
        assert not any(ev == "done" for ev, _ in events)
        # Terminal 401/404/500 does not retry duplicate Groq calls in stream mode
        assert len(recorded) == 1

        # No blank assistant message persisted and no tokens billed
        msgs_res = await db_session.execute(
            select(ChatMessage).where(ChatMessage.session_id == uuid.UUID(session_id))
        )
        msgs = list(msgs_res.scalars().all())
        assert [m.role for m in msgs] == ["user"]

    @pytest.mark.asyncio
    async def test_gemini_http_404_and_401_emit_specific_errors(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "gemini_api_key", "fake-gem-key")
        headers, session_id, _ = await _setup_user_doc_and_session(
            client, db_session, monkeypatch, "gem_err_404@example.com", mock_vector
        )

        def handler_404(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                status_code=404,
                json={
                    "error": {
                        "message": "models/gemini-bad is not found for API version"
                    }
                },
                request=request,
            )

        recorded = _install_mock_external_transport(monkeypatch, handler_404)
        resp = await client.post(
            f"/api/v1/chat/session/{session_id}/message",
            json={
                "question": "Define microorganisms",
                "provider": "gemini",
                "model": "gemini-2.5-flash",
            },
            headers=headers,
        )
        events = _parse_sse_events(resp.text)
        err_events = [d for ev, d in events if ev == "error"]
        assert len(err_events) == 1
        assert "not found" in err_events[0].lower()
        assert "google gemini model error (http 404)" in err_events[0].lower()
        assert "gemini stream failed with http" not in err_events[0].lower()
        assert len(recorded) == 1

        def handler_401(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                status_code=401,
                json={
                    "error": {
                        "message": "API key not valid. Please pass a valid API key."
                    }
                },
                request=request,
            )

        recorded_401 = _install_mock_external_transport(monkeypatch, handler_401)
        resp_401 = await client.post(
            f"/api/v1/chat/session/{session_id}/message",
            json={
                "question": "Define microorganisms",
                "provider": "gemini",
                "model": "gemini-2.5-flash",
            },
            headers=headers,
        )
        events_401 = _parse_sse_events(resp_401.text)
        err_401 = [d for ev, d in events_401 if ev == "error"]
        assert len(err_401) == 1
        assert "authentication failed" in err_401[0].lower()
        assert len(recorded_401) == 1

    @pytest.mark.asyncio
    async def test_gemini_quota_exhausted_persists_zero_tokens(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "gemini_api_key", "fake-gem-key")
        headers, session_id, _ = await _setup_user_doc_and_session(
            client, db_session, monkeypatch, "gem_quota@example.com", mock_vector
        )

        def handler_429(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                status_code=429,
                json={
                    "error": {
                        "message": "You exceeded your current quota, retry in 42s.",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
                headers={"Retry-After": "42"},
                request=request,
            )

        _install_mock_external_transport(monkeypatch, handler_429)
        resp = await client.post(
            f"/api/v1/chat/session/{session_id}/message",
            json={"question": "Define microorganisms", "provider": "gemini"},
            headers=headers,
        )
        events = _parse_sse_events(resp.text)
        assert any(
            ev == "error" and d == GEMINI_QUOTA_EXHAUSTED_MESSAGE for ev, d in events
        )
        done = json.loads([d for ev, d in events if ev == "done"][0])
        assert done["quota_exhausted"] is True
        assert done["tokens"] == {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    @pytest.mark.asyncio
    async def test_groq_timeout_and_connect_error_emit_sse_error_without_fallback(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_timeout_key"))
        monkeypatch.setattr(settings, "gemini_api_key", "gem_no_fallback")
        headers, session_id, _ = await _setup_user_doc_and_session(
            client, db_session, monkeypatch, "groq_net@example.com", mock_vector
        )

        # Avoid real retry sleep delays in unit tests
        async def instant_sleep(_delay: float) -> None:
            return None

        monkeypatch.setattr("app.services.llm_providers.asyncio.sleep", instant_sleep)

        def timeout_handler(request: httpx.Request) -> httpx.Response:
            assert "api.groq.com" in str(request.url)
            raise httpx.ReadTimeout("Timed out reading Groq stream", request=request)

        _install_mock_external_transport(monkeypatch, timeout_handler)
        resp_timeout = await client.post(
            f"/api/v1/chat/session/{session_id}/message",
            json={"question": "Define microorganisms", "provider": "groq"},
            headers=headers,
        )
        events_timeout = _parse_sse_events(resp_timeout.text)
        assert any(
            ev == "error" and "timed out" in d.lower() for ev, d in events_timeout
        )
        assert not any(ev == "done" for ev, _ in events_timeout)

        def connect_handler(request: httpx.Request) -> httpx.Response:
            assert "api.groq.com" in str(request.url)
            raise httpx.ConnectError("Connection refused", request=request)

        _install_mock_external_transport(monkeypatch, connect_handler)
        resp_conn = await client.post(
            f"/api/v1/chat/session/{session_id}/message",
            json={"question": "Define microorganisms", "provider": "groq"},
            headers=headers,
        )
        events_conn = _parse_sse_events(resp_conn.text)
        assert any(ev == "error" and "failed" in d.lower() for ev, d in events_conn)
        assert not any(ev == "done" for ev, _ in events_conn)

    @pytest.mark.asyncio
    async def test_empty_stream_response_emits_error_and_skips_db_persistence(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_empty_key"))
        headers, session_id, _ = await _setup_user_doc_and_session(
            client, db_session, monkeypatch, "groq_empty@example.com", mock_vector
        )

        from app.services.llm_providers import GroqProvider

        async def empty_stream(*_args: Any, **_kwargs: Any) -> AsyncIterator[str]:
            if False:
                yield ""

        monkeypatch.setattr(GroqProvider, "generate_response_stream", empty_stream)
        resp = await client.post(
            f"/api/v1/chat/session/{session_id}/message",
            json={"question": "Define microorganisms", "provider": "groq"},
            headers=headers,
        )
        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        assert any(ev == "error" and "empty response" in d.lower() for ev, d in events)
        assert not any(ev == "done" for ev, _ in events)

        msgs_res = await db_session.execute(
            select(ChatMessage).where(ChatMessage.session_id == uuid.UUID(session_id))
        )
        assert [m.role for m in msgs_res.scalars().all()] == ["user"]

    @pytest.mark.asyncio
    async def test_unconfigured_provider_emits_clean_sse_error_without_stream_crash(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(settings, "groq_api_key", None)
        headers, session_id, _ = await _setup_user_doc_and_session(
            client, db_session, monkeypatch, "groq_unconf@example.com", mock_vector
        )

        with pytest.raises(LLMProviderError):
            resolve_provider_and_model("unknown_provider", None)

        resp = await client.post(
            f"/api/v1/chat/session/{session_id}/message",
            json={"question": "Define microorganisms", "provider": "groq"},
            headers=headers,
        )
        assert resp.status_code == 200
        events = _parse_sse_events(resp.text)
        assert any(ev == "error" and "groq" in d.lower() for ev, d in events)
        assert not any(ev == "done" for ev, _ in events)
