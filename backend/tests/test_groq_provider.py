"""
Enterprise RAG AI Assistant — Groq LLM Provider Integration Tests
==================================================================
Covers Groq API provider configuration, completions, SSE streaming,
rate-limit/timeout/error handling, RAG grounding & abstention,
capability-aware Agent tool calling, and /rag/providers readiness endpoints.
All network calls are mocked — zero live API requests.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.agent_service import AgentService
from app.config.settings import settings
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.user import User
from app.services.embedding_service import EmbeddingService
from app.services.llm_providers import (
    GROQ_CHAT_COMPLETIONS_URL,
    GeminiProvider,
    GroqProvider,
    LLMProviderError,
    LLMQuotaExhaustedError,
    get_llm_provider,
    model_supports_tool_calling,
    resolve_provider_and_model,
)
from app.services.rag_service import NO_CONTEXT_ABSTENTION_MESSAGE


@pytest.fixture
def mock_vector() -> list[float]:
    return [0.1] * settings.vector_dimension


async def _register_and_login(client: AsyncClient, email: str) -> str:
    password = "SecurePassword123!"
    await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "full_name": "Groq Test User"},
    )
    resp = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    return str(resp.json()["access_token"])


@pytest.fixture(autouse=True)
def _block_live_outbound_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block any accidental real outbound HTTP call during Groq offline tests."""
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


def _patch_groq_post(responses: list[httpx.Response] | httpx.Response) -> object:
    """
    Patch httpx.AsyncClient.post ONLY for outbound Groq API URLs,
    leaving FastAPI ASGITransport client.post() calls untouched.
    """
    original_post = httpx.AsyncClient.post
    seq = list(responses) if isinstance(responses, list) else [responses]
    state = {"count": 0}

    async def routed_post(
        self: httpx.AsyncClient,
        url: httpx.URL | str,
        *args: object,
        **kwargs: object,
    ) -> httpx.Response:
        if str(url) == GROQ_CHAT_COMPLETIONS_URL:
            idx = min(state["count"], len(seq) - 1)
            state["count"] += 1
            return seq[idx]
        return await original_post(self, url, *args, **kwargs)  # type: ignore[arg-type]

    mock_patch = patch("httpx.AsyncClient.post", side_effect=routed_post, autospec=True)
    return mock_patch, state


# =============================================================================
# 1. Configuration, Factory & Model Selection Tests
# =============================================================================


class TestGroqConfigurationAndFactory:
    """Verify Groq env configuration, secret masking, and provider factory behavior."""

    @pytest.mark.asyncio
    async def test_missing_groq_api_key_raises_safe_error_while_gemini_works(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Missing GROQ_API_KEY raises safe 503 LLMProviderError without breaking Gemini."""
        monkeypatch.setattr(settings, "groq_api_key", None)
        monkeypatch.setattr(settings, "gemini_api_key", "mock-gemini-key")

        groq = get_llm_provider("groq")
        assert isinstance(groq, GroqProvider)
        with pytest.raises(LLMProviderError) as exc_info:
            await groq.generate_response("sys", "hello")
        assert "GROQ_API_KEY" in exc_info.value.message
        assert exc_info.value.status_code == 503

        gemini = get_llm_provider("gemini")
        assert isinstance(gemini, GeminiProvider)

    def test_configured_groq_key_and_default_provider_preservation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Default provider stays Gemini unless Groq is explicitly requested or configured default."""
        secret_val = "gsk_super_secret_mock_key_value_123"
        monkeypatch.setattr(settings, "groq_api_key", SecretStr(secret_val))
        monkeypatch.setattr(settings, "llm_provider", "gemini")

        assert settings.is_groq_configured() is True
        assert secret_val not in str(settings.groq_api_key)
        assert secret_val not in repr(settings.groq_api_key)

        default_llm = get_llm_provider()
        assert isinstance(default_llm, GeminiProvider)

        groq_llm = get_llm_provider("groq", model="llama-3.1-8b-instant")
        assert isinstance(groq_llm, GroqProvider)
        assert groq_llm.model == "llama-3.1-8b-instant"

        # Mismatched Gemini model name when Groq is chosen falls back cleanly to Groq default
        prov, resolved_model = resolve_provider_and_model("groq", "gemini-3.5-flash")
        assert prov == "groq"
        assert resolved_model == settings.groq_model

        with pytest.raises(LLMProviderError, match="Unsupported LLM provider"):
            get_llm_provider("unknown_provider")

    @pytest.mark.asyncio
    async def test_providers_endpoint_reports_status_without_secrets(
        self,
        client: AsyncClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """GET /api/v1/rag/providers reports configured booleans and never leaks API keys."""
        token = await _register_and_login(client, "groq_prov_status@example.com")
        headers = {"Authorization": f"Bearer {token}"}

        # 1. Missing Groq key -> groq configured=False, /rag/models still only lists Gemini
        monkeypatch.setattr(settings, "gemini_api_key", "AIzaMockGeminiSecret999")
        monkeypatch.setattr(settings, "groq_api_key", None)

        res_prov_off = await client.get("/api/v1/rag/providers", headers=headers)
        assert res_prov_off.status_code == 200
        body_off = res_prov_off.json()
        assert "AIzaMockGeminiSecret999" not in res_prov_off.text
        by_id_off = {item["provider"]: item for item in body_off}
        assert by_id_off["gemini"]["configured"] is True
        assert by_id_off["gemini"]["is_default"] is True
        assert by_id_off["groq"]["configured"] is False

        # 2. Configured Groq key -> both configured=True and /rag/models lists Groq models too
        monkeypatch.setattr(
            settings, "groq_api_key", SecretStr("gsk_mock_secret_never_leak")
        )
        res_prov_on = await client.get("/api/v1/rag/providers", headers=headers)
        assert res_prov_on.status_code == 200
        assert "gsk_mock_secret_never_leak" not in res_prov_on.text
        by_id_on = {item["provider"]: item for item in res_prov_on.json()}
        assert by_id_on["groq"]["configured"] is True
        assert any(
            m["model_name"] == "llama-3.3-70b-versatile"
            for m in by_id_on["groq"]["models"]
        )

        res_models = await client.get("/api/v1/rag/models", headers=headers)
        assert res_models.status_code == 200
        providers_in_models = {m["provider"] for m in res_models.json()}
        assert {"GEMINI", "GROQ"}.issubset(providers_in_models)


# =============================================================================
# 2. Groq Completion, Streaming & Error Handling Tests
# =============================================================================


class TestGroqProviderExecution:
    """Tests normal completion, SSE streaming, errors, timeouts, and rate limits."""

    @pytest.mark.asyncio
    async def test_groq_normal_completion_and_headers(self) -> None:
        """GroqProvider formats OpenAI chat payload, sends Bearer auth, and parses usage."""
        provider = GroqProvider(
            api_key="gsk_test_key_123", model="llama-3.3-70b-versatile"
        )
        mock_response = httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Grounded Groq response [1].",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 11,
                    "total_tokens": 36,
                },
            },
            request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
        )

        with patch("httpx.AsyncClient.post", return_value=mock_response) as mock_post:
            text, usage = await provider.generate_response(
                system_prompt="You are grounded.",
                user_prompt="Summarize context",
                temperature=0.1,
                max_tokens=512,
            )

        assert text == "Grounded Groq response [1]."
        assert usage == {
            "prompt_tokens": 25,
            "completion_tokens": 11,
            "total_tokens": 36,
        }
        call_kwargs = mock_post.call_args.kwargs
        assert call_kwargs["json"]["model"] == "llama-3.3-70b-versatile"
        assert call_kwargs["json"]["temperature"] == 0.1
        assert call_kwargs["json"]["max_tokens"] == 512
        assert call_kwargs["headers"]["Authorization"] == "Bearer gsk_test_key_123"

    @pytest.mark.asyncio
    async def test_groq_streaming_completion(self) -> None:
        """GroqProvider parses OpenAI SSE delta stream incrementally up to [DONE]."""
        provider = GroqProvider(api_key="gsk_stream_key", model="llama-3.1-8b-instant")

        sse_lines = [
            'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            "",
            'data: {"choices":[{"delta":{"content":" Groq"}}]}',
            'data: {"choices":[{"delta":{"content":" [1]."}}]}',
            "data: [DONE]",
        ]

        class FakeStreamResponse:
            status_code = 200
            is_success = True
            headers: dict[str, str] = {}

            async def __aenter__(self) -> FakeStreamResponse:
                return self

            async def __aexit__(self, *_args: object) -> None:
                return None

            async def aiter_lines(self) -> AsyncIterator[str]:
                for ln in sse_lines:
                    yield ln

        with patch("httpx.AsyncClient.stream", return_value=FakeStreamResponse()):
            chunks = [
                tok
                async for tok in provider.generate_response_stream(
                    system_prompt="sys",
                    user_prompt="hi",
                    temperature=0.2,
                    max_tokens=200,
                )
            ]

        assert "".join(chunks) == "Hello Groq [1]."

    @pytest.mark.asyncio
    async def test_groq_api_error_never_leaks_key(self) -> None:
        """HTTP 401/500 errors map cleanly to LLMProviderError without leaking secret keys."""
        secret = "gsk_very_secret_do_not_leak"
        provider = GroqProvider(api_key=secret, model="llama-3.3-70b-versatile")

        auth_resp = httpx.Response(
            status_code=401,
            json={"error": {"message": "Invalid API Key"}},
            request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
        )
        with patch("httpx.AsyncClient.post", return_value=auth_resp):
            with pytest.raises(LLMProviderError) as exc_info:
                await provider.generate_response("sys", "usr")
        assert exc_info.value.status_code == 401
        assert secret not in exc_info.value.message

    @pytest.mark.asyncio
    async def test_groq_timeout_raises_provider_error(self) -> None:
        """HTTPX timeout retries bounded times and raises clean 504 LLMProviderError."""
        provider = GroqProvider(api_key="gsk_timeout_key")

        with (
            patch(
                "httpx.AsyncClient.post",
                side_effect=httpx.ReadTimeout("timed out"),
            ),
            patch("asyncio.sleep", new=AsyncMock()),
        ):
            with pytest.raises(LLMProviderError) as exc_info:
                await provider.generate_response("sys", "usr")
        assert exc_info.value.status_code == 504
        assert "timed out" in exc_info.value.message.lower()

    @pytest.mark.asyncio
    async def test_groq_rate_limit_transient_retry_and_quota_exhausted(self) -> None:
        """Burst 429 retries cleanly; daily quota exhaustion raises LLMQuotaExhaustedError."""
        provider = GroqProvider(api_key="gsk_rl_key")

        burst_429 = httpx.Response(
            status_code=429,
            headers={"Retry-After": "1"},
            json={
                "error": {
                    "message": "Rate limit reached",
                    "code": "rate_limit_exceeded",
                }
            },
            request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
        )
        ok_200 = httpx.Response(
            status_code=200,
            json={
                "choices": [{"message": {"content": "Recovered after 429"}}],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8,
                },
            },
            request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
        )

        with (
            patch("httpx.AsyncClient.post", side_effect=[burst_429, ok_200]),
            patch("asyncio.sleep", new=AsyncMock()),
        ):
            text, _ = await provider.generate_response("sys", "usr")
        assert text == "Recovered after 429"

        quota_429 = httpx.Response(
            status_code=429,
            json={
                "error": {
                    "message": "Rate limit reached on tokens per day (TPD).",
                    "code": "rate_limit_exceeded",
                }
            },
            request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
        )
        with patch("httpx.AsyncClient.post", return_value=quota_429):
            with pytest.raises(LLMQuotaExhaustedError) as q_exc:
                await provider.generate_response("sys", "usr")
        assert "Groq" in q_exc.value.message


# =============================================================================
# 3. RAG, Streaming Chat & Abstention Compatibility Tests
# =============================================================================


class TestGroqRAGAndChatCompatibility:
    """Verify Groq receives retrieved context, preserves citations, streams, and abstains cleanly."""

    @pytest.mark.asyncio
    async def test_groq_grounded_rag_citations_and_no_context_abstention(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Groq RAG preserves hybrid retrieval, citations, provider metrics, and abstention."""
        token = await _register_and_login(client, "groq_rag_user@example.com")
        headers = {"Authorization": f"Bearer {token}"}
        monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_mock_rag_key"))

        res_u = await db_session.execute(
            select(User).where(User.email == "groq_rag_user@example.com")
        )
        user = res_u.scalar_one()

        doc_id = uuid.uuid4()
        doc = Document(
            id=doc_id,
            user_id=user.id,
            original_filename="groq_architecture.txt",
            stored_filename="groq_architecture.txt",
            mime_type="text/plain",
            file_size=128,
            sha256_hash="hashgroqrag1",
            storage_path="/tmp/groq_architecture.txt",
            processing_status="COMPLETED",
        )
        chunk = Chunk(
            id=uuid.uuid4(),
            document_id=doc_id,
            chunk_index=0,
            text="NexusAI runs FastAPI with PostgreSQL pgvector and supports Groq inference.",
            token_count=12,
            character_count=75,
            word_count=11,
            reading_time_estimate=1.0,
            sha256_hash="hashgroqragchunk1",
            language="en",
            embedding=mock_vector,
        )
        db_session.add_all([doc, chunk])
        await db_session.commit()

        # 1. Grounded query using Groq
        with (
            patch(
                "app.services.embedding_service.EmbeddingService.embed_batch",
                return_value=[mock_vector],
            ),
            patch(
                "app.services.llm_providers.GroqProvider.generate_response",
                return_value=(
                    "NexusAI supports Groq inference backed by pgvector [1].",
                    {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                ),
            ) as mock_groq_gen,
        ):
            rag_resp = await client.post(
                "/api/v1/rag/query",
                json={
                    "question": "Does NexusAI support Groq?",
                    "top_k": 3,
                    "threshold": 0.0,
                    "provider": "groq",
                    "model": "llama-3.3-70b-versatile",
                },
                headers=headers,
            )

        assert rag_resp.status_code == 200, rag_resp.text
        mock_groq_gen.assert_called_once()
        data = rag_resp.json()
        assert data["provider"] == "GROQ"
        assert data["model_name"] == "llama-3.3-70b-versatile"
        assert len(data["citations"]) == 1
        assert data["citations"][0]["document_title"] == "groq_architecture.txt"
        assert "pgvector" in mock_groq_gen.call_args.kwargs["system_prompt"]

        # Stats track GROQ usage
        stats_resp = await client.get("/api/v1/rag/statistics", headers=headers)
        assert stats_resp.status_code == 200
        assert stats_resp.json()["provider_distribution"]["GROQ"] >= 1

        # 2. No-context abstention skips Groq call cleanly
        with (
            patch(
                "app.services.embedding_service.EmbeddingService.embed_batch",
                return_value=[mock_vector],
            ),
            patch(
                "app.services.llm_providers.GroqProvider.generate_response"
            ) as mock_groq_unused,
        ):
            abst_resp = await client.post(
                "/api/v1/rag/query",
                json={
                    "question": "Unrelated question",
                    "top_k": 3,
                    "threshold": 0.99,
                    "filters": {"document_ids": [str(uuid.uuid4())]},
                    "provider": "groq",
                },
                headers=headers,
            )

        assert abst_resp.status_code == 200
        mock_groq_unused.assert_not_called()
        assert abst_resp.json()["answer"] == NO_CONTEXT_ABSTENTION_MESSAGE

    @pytest.mark.asyncio
    async def test_groq_chat_sse_streaming_endpoint(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Chat SSE endpoint streams Groq tokens with citations and handles completion."""
        token = await _register_and_login(client, "groq_stream_user@example.com")
        headers = {"Authorization": f"Bearer {token}"}
        monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_mock_stream_key"))

        res_u = await db_session.execute(
            select(User).where(User.email == "groq_stream_user@example.com")
        )
        user = res_u.scalar_one()

        doc_id = uuid.uuid4()
        doc = Document(
            id=doc_id,
            user_id=user.id,
            original_filename="stream_notes.txt",
            stored_filename="stream_notes.txt",
            mime_type="text/plain",
            file_size=64,
            sha256_hash="hashgroqstreamdoc",
            storage_path="/tmp/stream_notes.txt",
            processing_status="COMPLETED",
        )
        chunk = Chunk(
            id=uuid.uuid4(),
            document_id=doc_id,
            chunk_index=0,
            text="Groq delivers low-latency streaming tokens.",
            token_count=8,
            character_count=43,
            word_count=6,
            reading_time_estimate=1.0,
            sha256_hash="hashgroqstreamchunk",
            language="en",
            embedding=mock_vector,
        )
        db_session.add_all([doc, chunk])
        await db_session.commit()

        sess_resp = await client.post(
            "/api/v1/chat/session",
            json={"title": "Groq Chat"},
            headers=headers,
        )
        session_id = sess_resp.json()["id"]

        async def mock_embed_batch(
            _self: EmbeddingService, texts: list[str]
        ) -> list[list[float]]:
            return [mock_vector for _ in texts]

        monkeypatch.setattr(EmbeddingService, "embed_batch", mock_embed_batch)

        async def mock_groq_stream(
            *args: object, **kwargs: object
        ) -> AsyncIterator[str]:
            yield "Groq "
            yield "streams "
            yield "fast [1]."

        monkeypatch.setattr(GroqProvider, "generate_response_stream", mock_groq_stream)

        resp = await client.post(
            f"/api/v1/chat/session/{session_id}/message",
            json={
                "question": "How fast is Groq streaming?",
                "provider": "groq",
                "model": "llama-3.1-8b-instant",
            },
            headers=headers,
        )
        assert resp.status_code == 200
        body = resp.text
        assert "event: citations" in body
        assert "event: token" in body
        assert "event: done" in body
        assert "fast [1]." in body


# =============================================================================
# 4. Agent Tool Calling, Capability Detection & Error Handling Tests
# =============================================================================


class TestGroqAgentIntegration:
    """Tests Groq native tool calling, unsupported model fallback, and error/timeout safety."""

    @pytest.mark.asyncio
    async def test_agent_executes_groq_native_tool_calling(
        self,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Tool-capable Groq model runs generate_tool_plan -> semantic_search -> final answer."""
        from app.core.security import hash_password

        user = User(
            id=uuid.uuid4(),
            email="groq_agent@example.com",
            full_name="Groq Agent User",
            hashed_password=hash_password("SecurePassword123!"),
            is_active=True,
        )
        doc_id = uuid.uuid4()
        doc = Document(
            id=doc_id,
            user_id=user.id,
            original_filename="agent_guide.txt",
            stored_filename="agent_guide.txt",
            mime_type="text/plain",
            file_size=64,
            sha256_hash="hashgroqagentdoc",
            storage_path="/tmp/agent_guide.txt",
            processing_status="COMPLETED",
        )
        chunk = Chunk(
            id=uuid.uuid4(),
            document_id=doc_id,
            chunk_index=0,
            text="Agent tool execution policy requires bounded timeouts.",
            token_count=8,
            character_count=53,
            word_count=7,
            reading_time_estimate=1.0,
            sha256_hash="hashgroqagentchunk",
            language="en",
            embedding=mock_vector,
        )
        db_session.add_all([user, doc, chunk])
        await db_session.commit()

        monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_agent_key"))
        monkeypatch.setattr(settings, "enable_langgraph", False)

        tool_call_resp = httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "semantic_search",
                                        "arguments": json.dumps(
                                            {
                                                "query": "tool execution policy",
                                                "top_k": 3,
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
        )
        answer_resp = httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<reasoning>Checked retrieved chunk.</reasoning>Tool execution uses bounded timeouts [1].",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 15,
                    "total_tokens": 55,
                },
            },
            request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
        )

        service = AgentService()
        with (
            patch("httpx.AsyncClient.post", side_effect=[tool_call_resp, answer_resp]),
            patch(
                "app.agents.tools.semantic_search.RetrievalService.search_semantic",
                new=AsyncMock(return_value=[(chunk, doc, 0.91)]),
            ),
        ):
            res = await service.run(
                db=db_session,
                question="What is the agent tool timeout policy?",
                user_id=user.id,
                provider_name="groq",
                model_name="llama-3.3-70b-versatile",
            )

        assert res.success is True
        assert res.provider == "groq"
        assert res.model_name == "llama-3.3-70b-versatile"
        assert len(res.tool_call_records) == 1
        assert res.tool_call_records[0].tool_id == "semantic_search"
        assert "bounded timeouts" in res.final_answer
        assert len(res.citations or []) == 1

    @pytest.mark.asyncio
    async def test_agent_capability_fallback_for_non_tool_groq_model(
        self,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Models without tool-calling support skip tool-planning LLM call and use semantic_search safely."""
        from app.core.security import hash_password

        assert model_supports_tool_calling("groq", "llama-3.3-70b-versatile") is True
        assert model_supports_tool_calling("groq", "whisper-large-v3") is False
        assert (
            model_supports_tool_calling("groq", "meta-llama/llama-guard-4-12b") is False
        )

        user = User(
            id=uuid.uuid4(),
            email="groq_notool@example.com",
            full_name="Groq NoTool User",
            hashed_password=hash_password("SecurePassword123!"),
            is_active=True,
        )
        doc_id = uuid.uuid4()
        doc = Document(
            id=doc_id,
            user_id=user.id,
            original_filename="fallback_notes.txt",
            stored_filename="fallback_notes.txt",
            mime_type="text/plain",
            file_size=64,
            sha256_hash="hashgroqnotool",
            storage_path="/tmp/fallback_notes.txt",
            processing_status="COMPLETED",
        )
        chunk = Chunk(
            id=uuid.uuid4(),
            document_id=doc_id,
            chunk_index=0,
            text="Fallback retrieval ensures grounded answers.",
            token_count=6,
            character_count=44,
            word_count=5,
            reading_time_estimate=1.0,
            sha256_hash="hashgroqnotoolchunk",
            language="en",
            embedding=mock_vector,
        )
        db_session.add_all([user, doc, chunk])
        await db_session.commit()

        monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_notool_key"))
        monkeypatch.setattr(settings, "enable_langgraph", False)

        answer_only = AsyncMock(
            return_value=(
                "Grounded answer via fallback retrieval [1].",
                {"prompt_tokens": 12, "completion_tokens": 8},
            )
        )
        mock_tool_plan = AsyncMock()

        service = AgentService()
        with (
            patch.object(GroqProvider, "generate_response", answer_only),
            patch.object(GroqProvider, "generate_tool_plan", mock_tool_plan),
            patch(
                "app.agents.tools.semantic_search.RetrievalService.search_semantic",
                new=AsyncMock(return_value=[(chunk, doc, 0.88)]),
            ),
        ):
            res = await service.run(
                db=db_session,
                question="How does fallback work?",
                user_id=user.id,
                provider_name="groq",
                model_name="legacy-text-only-model",
            )

        # Tool planning LLM call was skipped because model lacks tool-calling support
        mock_tool_plan.assert_not_called()
        answer_only.assert_called_once()
        assert res.success is True
        assert len(res.tool_call_records) == 1
        assert res.tool_call_records[0].tool_id == "semantic_search"

    @pytest.mark.asyncio
    async def test_agent_groq_timeout_degrades_gracefully(
        self,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Groq timeout during final agent answer returns structured fallback without crashing."""
        from app.core.security import hash_password

        user = User(
            id=uuid.uuid4(),
            email="groq_agent_to@example.com",
            full_name="Groq Timeout User",
            hashed_password=hash_password("SecurePassword123!"),
            is_active=True,
        )
        db_session.add(user)
        await db_session.commit()

        monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_to_key"))
        monkeypatch.setattr(settings, "enable_langgraph", False)

        service = AgentService()
        with (
            patch.object(
                GroqProvider,
                "generate_tool_plan",
                side_effect=LLMProviderError(
                    "Groq API request timed out.", status_code=504
                ),
            ),
            patch.object(
                GroqProvider,
                "generate_response",
                side_effect=LLMProviderError(
                    "Groq API request timed out.", status_code=504
                ),
            ),
            patch(
                "app.agents.tools.semantic_search.RetrievalService.search_semantic",
                new=AsyncMock(return_value=[]),
            ),
        ):
            res = await service.run(
                db=db_session,
                question="Summarize report",
                user_id=user.id,
                provider_name="groq",
                model_name="llama-3.3-70b-versatile",
            )

        assert res.success is False
        assert "timed out" in (res.error_message or "").lower()


# =============================================================================
# 5. Groq Auth/Model Error Classification & Usage Accounting Tests
# =============================================================================


class TestGroqErrorClassificationAndUsageAccounting:
    """Offline tests covering placeholder keys, 401/403/404 isolation, no Gemini fallback, and usage meters."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_key",
        ["", "   ", '"   "', "your-groq-api-key", "placeholder", "gsk_with space"],
    )
    async def test_missing_or_placeholder_groq_key_fails_locally_without_network(
        self, bad_key: str
    ) -> None:
        """Missing, whitespace, or placeholder Groq keys fail locally (503) before any HTTP call."""
        provider = GroqProvider(api_key=bad_key, model="qwen/qwen3.8-27b")
        with patch("httpx.AsyncClient.post") as mock_post:
            with pytest.raises(LLMProviderError) as exc_info:
                await provider.generate_response("sys", "Define microorganisms")
        assert exc_info.value.status_code == 503
        mock_post.assert_not_called()

    @pytest.mark.asyncio
    async def test_groq_401_403_404_distinct_messages_and_zero_retries(self) -> None:
        """401 auth, 403 permission, and 404 invalid model map distinctly with zero retries."""
        provider = GroqProvider(api_key="gsk_valid_format_key", model="bad/model")

        cases = [
            (401, {"error": {"message": "Invalid API Key"}}, "authentication failed"),
            (403, {"error": {"message": "Forbidden organization"}}, "access denied"),
            (
                404,
                {
                    "error": {
                        "message": "The model `bad/model` does not exist",
                        "code": "model_not_found",
                    }
                },
                "model error",
            ),
        ]
        for code, body_json, expected_phrase in cases:
            mock_resp = httpx.Response(
                status_code=code,
                json=body_json,
                request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
            )
            with patch("httpx.AsyncClient.post", return_value=mock_resp) as mock_post:
                with pytest.raises(LLMProviderError) as exc_info:
                    await provider.generate_response("sys", "usr")
            assert exc_info.value.status_code == code
            assert expected_phrase in exc_info.value.message.lower()
            assert mock_post.call_count == 1  # Zero uncontrolled retries

    @pytest.mark.asyncio
    async def test_agent_groq_401_aborts_cleanly_no_gemini_fallback_and_zero_successful_usage(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Agent Groq 401 never falls back to Gemini, runs zero tools/tokens, and preserves usage accuracy."""
        token = await _register_and_login(client, "groq_auth_acct@example.com")
        headers = {"Authorization": f"Bearer {token}"}
        monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_stale_mock_key"))

        auth_401_resp = httpx.Response(
            status_code=401,
            json={"error": {"message": "Invalid API Key"}},
            request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
        )
        groq_patch, call_state = _patch_groq_post(auth_401_resp)  # type: ignore[misc]
        with (
            groq_patch,
            patch.object(
                GeminiProvider,
                "generate_response",
                side_effect=AssertionError("Must never silently fall back to Gemini"),
            ),
        ):
            agent_resp = await client.post(
                "/api/v1/agent/chat",
                json={
                    "question": "Define microorganisms",
                    "provider": "groq",
                    "model": "qwen/qwen3.8-27b",
                },
                headers=headers,
            )

        assert agent_resp.status_code == 200
        data = agent_resp.json()
        assert data["success"] is False
        assert data["provider"] == "groq"
        assert "authentication failed" in (data["error_message"] or "").lower()
        assert data["total_tool_calls"] == 0
        assert data["prompt_tokens"] == 0
        assert data["completion_tokens"] == 0
        assert (
            call_state["count"] == 1
        )  # Failed fast on intent step without 2nd Groq call

        # Agent statistics separate failed attempts from successful completions
        agent_stats = await client.get("/api/v1/agent/statistics", headers=headers)
        assert agent_stats.status_code == 200
        st = agent_stats.json()
        assert st["successful_runs"] == 0
        assert st["failed_runs"] == 1
        assert st["total_tool_calls"] == 0

        # Dashboard 5,000-query sidebar meter remains 0
        dash_stats = await client.get("/api/v1/dashboard/statistics", headers=headers)
        assert dash_stats.status_code == 200
        assert dash_stats.json()["todays_queries"] == 0

    @pytest.mark.asyncio
    async def test_rag_quota_failure_records_zero_usage_while_success_counts_normally(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Failed Groq quota RAG call records 0 tokens and does not increment 5,000-query meter; success does."""
        token = await _register_and_login(client, "groq_quota_acct@example.com")
        headers = {"Authorization": f"Bearer {token}"}
        monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_quota_acct_key"))

        res_u = await db_session.execute(
            select(User).where(User.email == "groq_quota_acct@example.com")
        )
        user = res_u.scalar_one()

        doc_id = uuid.uuid4()
        doc = Document(
            id=doc_id,
            user_id=user.id,
            original_filename="bio_notes.txt",
            stored_filename="bio_notes.txt",
            mime_type="text/plain",
            file_size=64,
            sha256_hash="hashbionotesdoc",
            storage_path="/tmp/bio_notes.txt",
            processing_status="COMPLETED",
        )
        chunk = Chunk(
            id=uuid.uuid4(),
            document_id=doc_id,
            chunk_index=0,
            text="Microorganisms include bacteria, archaea, fungi, and protozoa.",
            token_count=9,
            character_count=62,
            word_count=8,
            reading_time_estimate=1.0,
            sha256_hash="hashbionoteschunk",
            language="en",
            embedding=mock_vector,
        )
        db_session.add_all([doc, chunk])
        await db_session.commit()

        # 1. Quota failure returns citations honestly with 0 fabricated tokens & 0 usage count
        quota_429 = httpx.Response(
            status_code=429,
            json={
                "error": {
                    "message": "Rate limit reached on requests per day (RPD).",
                    "code": "rate_limit_exceeded",
                }
            },
            request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
        )
        groq_quota_patch, _ = _patch_groq_post(quota_429)  # type: ignore[misc]
        with (
            patch(
                "app.services.embedding_service.EmbeddingService.embed_batch",
                return_value=[mock_vector],
            ),
            groq_quota_patch,
        ):
            fail_resp = await client.post(
                "/api/v1/rag/query",
                json={
                    "question": "Define microorganisms",
                    "top_k": 3,
                    "threshold": 0.0,
                    "provider": "groq",
                },
                headers=headers,
            )

        assert fail_resp.status_code == 200
        fail_data = fail_resp.json()
        assert fail_data["tokens_used"]["total_tokens"] == 0
        assert len(fail_data["citations"]) == 1

        dash_after_fail = await client.get(
            "/api/v1/dashboard/statistics", headers=headers
        )
        assert dash_after_fail.json()["todays_queries"] == 0

        # 2. Successful mocked response increments todays_queries & records tokens normally
        ok_200 = httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Microorganisms include bacteria and fungi [1]."
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 22,
                    "completion_tokens": 9,
                    "total_tokens": 31,
                },
            },
            request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
        )
        groq_ok_patch, _ = _patch_groq_post(ok_200)  # type: ignore[misc]
        with (
            patch(
                "app.services.embedding_service.EmbeddingService.embed_batch",
                return_value=[mock_vector],
            ),
            groq_ok_patch,
        ):
            ok_resp = await client.post(
                "/api/v1/rag/query",
                json={
                    "question": "Define microorganisms",
                    "top_k": 3,
                    "threshold": 0.0,
                    "provider": "groq",
                },
                headers=headers,
            )

        assert ok_resp.status_code == 200
        assert ok_resp.json()["tokens_used"]["total_tokens"] == 31

        dash_after_ok = await client.get(
            "/api/v1/dashboard/statistics", headers=headers
        )
        assert dash_after_ok.json()["todays_queries"] == 1

    @pytest.mark.asyncio
    async def test_agent_groq_selected_succeeds_and_counts_successful_run(
        self,
        client: AsyncClient,
        db_session: AsyncSession,
        mock_vector: list[float],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Selecting Groq in Agent calls GroqProvider, returns answer, and records successful_runs=1."""
        token = await _register_and_login(client, "groq_ok_agent@example.com")
        headers = {"Authorization": f"Bearer {token}"}
        monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_ok_agent_key"))

        res_u = await db_session.execute(
            select(User).where(User.email == "groq_ok_agent@example.com")
        )
        user = res_u.scalar_one()

        doc_id = uuid.uuid4()
        doc = Document(
            id=doc_id,
            user_id=user.id,
            original_filename="microbio.txt",
            stored_filename="microbio.txt",
            mime_type="text/plain",
            file_size=64,
            sha256_hash="hashmicrobiodoc",
            storage_path="/tmp/microbio.txt",
            processing_status="COMPLETED",
        )
        chunk = Chunk(
            id=uuid.uuid4(),
            document_id=doc_id,
            chunk_index=0,
            text="Microorganisms are microscopic organisms such as bacteria.",
            token_count=9,
            character_count=58,
            word_count=8,
            reading_time_estimate=1.0,
            sha256_hash="hashmicrobiochunk",
            language="en",
            embedding=mock_vector,
        )
        db_session.add_all([doc, chunk])
        await db_session.commit()

        intent_resp = httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "semantic_search",
                                        "arguments": '{"query": "microorganisms"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
        )
        answer_resp = httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "<reasoning>Checked doc.</reasoning>\nMicroorganisms are microscopic organisms [1]."
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 45,
                    "completion_tokens": 12,
                    "total_tokens": 57,
                },
            },
            request=httpx.Request("POST", GROQ_CHAT_COMPLETIONS_URL),
        )

        groq_agent_patch, _ = _patch_groq_post([intent_resp, answer_resp])  # type: ignore[misc]
        with (
            patch(
                "app.services.embedding_service.EmbeddingService.embed_batch",
                return_value=[mock_vector],
            ),
            groq_agent_patch,
            patch.object(
                GeminiProvider,
                "generate_response",
                side_effect=AssertionError("Must use Groq, not Gemini"),
            ),
        ):
            agent_resp = await client.post(
                "/api/v1/agent/chat",
                json={
                    "question": "Define microorganisms",
                    "provider": "groq",
                    "model": "qwen/qwen3.8-27b",
                },
                headers=headers,
            )

        assert agent_resp.status_code == 200
        body = agent_resp.json()
        assert body["success"] is True
        assert body["provider"] == "groq"
        assert body["prompt_tokens"] == 45
        assert body["completion_tokens"] == 12
        assert body["total_tool_calls"] == 1

        stats_resp = await client.get("/api/v1/agent/statistics", headers=headers)
        assert stats_resp.status_code == 200
        st = stats_resp.json()
        assert st["successful_runs"] == 1
        assert st["failed_runs"] == 0
