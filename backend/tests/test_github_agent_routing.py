"""
Enterprise RAG AI Assistant — GitHub Agent Routing & Execution Regression Tests
================================================================================
100% offline mocked test suite covering:
  - Test A: GitHub routing + all 7 Phase 2 GitHub prompt patterns
  - Test B: Normal uploaded document retrieval preservation
  - Test C: Mixed GitHub + uploaded document request separation
  - Test D: GitHub disconnected (no fake results, no document fallback)
  - Test E: GitHub API failure (honest error, no document fallback, zero token leakage)
  - Test F: Multi-user GitHub token & result isolation + parameter sanitization
  - Phase 3 Observability: github_search / semantic_search metrics & mock mode marker
"""

from __future__ import annotations

import json
import uuid
from contextlib import ExitStack
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.agent_service import (
    AgentService,
    analyze_github_intent,
    sanitize_tool_parameters,
)
from app.agents.observability import agent_metrics
from app.agents.tools.github_tool import GitHubSearchTool, _parse_github_repo
from app.core.encryption import DecryptionError
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.enums import UserRole
from app.models.user import User
from app.services.auth_service import hash_password
from app.services.llm_providers import LLMProviderError
from app.services.oauth_vault_service import OAuthVaultService


async def _create_user_with_env_doc(
    db: AsyncSession, email: str
) -> tuple[User, Document, Chunk]:
    """Create a user who also owns an Environmental Science PDF chunk."""
    user = User(
        id=uuid.uuid4(),
        email=email,
        hashed_password=hash_password("SecureTestPassword123!"),
        full_name="GitHub Agent Test User",
        role=UserRole.USER,
        is_active=True,
    )
    db.add(user)
    await db.flush()

    doc = Document(
        id=uuid.uuid4(),
        user_id=user.id,
        original_filename="Environmental_Science.pdf",
        stored_filename="env_sci.pdf",
        mime_type="application/pdf",
        file_size=2048,
        sha256_hash=f"sha-{uuid.uuid4()}",
        storage_path="/tmp/env_sci.pdf",
        processing_status="COMPLETED",
    )
    db.add(doc)
    await db.flush()

    chunk = Chunk(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        text="Microorganisms decompose organic matter in wetland ecosystems.",
        token_count=9,
        character_count=62,
        word_count=8,
        reading_time_estimate=0.1,
        sha256_hash=f"chunk-{uuid.uuid4()}",
        language="en",
        page_number=3,
        section_title="Ecology",
    )
    db.add(chunk)
    await db.commit()
    return user, doc, chunk


async def _register_and_login(client: AsyncClient, email: str) -> tuple[uuid.UUID, str]:
    password = "SecureTestPassword123!"
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "full_name": "Agent User"},
    )
    user_id = uuid.UUID(reg.json()["id"])
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    return user_id, str(login.json()["access_token"])


def _build_mock_github_transport(
    token_repo_map: dict[str, list[dict[str, Any]]],
    token_user_map: dict[str, str] | None = None,
    force_status: int | None = None,
) -> httpx.MockTransport:
    """Offline MockTransport for api.github.com returning user-scoped repos or errors."""

    def handler(request: httpx.Request) -> httpx.Response:
        if force_status is not None:
            return httpx.Response(
                force_status, json={"message": f"Mocked HTTP {force_status}"}
            )

        auth_header = request.headers.get("Authorization", "")
        token = auth_header.removeprefix("Bearer ").strip()

        if request.url.path == "/user":
            login = (token_user_map or {}).get(token, "octocat")
            return httpx.Response(200, json={"login": login})

        if request.url.path == "/user/repos":
            repos = token_repo_map.get(token, [])
            return httpx.Response(200, json=repos)

        if request.url.path == "/search/repositories":
            repos = token_repo_map.get(token, [])
            return httpx.Response(200, json={"items": repos})

        if request.url.path == "/search/issues":
            return httpx.Response(200, json={"items": []})

        return httpx.Response(404, json={"message": "Not Found"})

    return httpx.MockTransport(handler)


def _patch_github_http_client(transport: httpx.MockTransport) -> Any:
    """Patch personal_app_base._build_http_client with offline MockTransport."""

    def factory(bearer_token: str, host: str) -> httpx.AsyncClient:
        assert host == "api.github.com"
        return httpx.AsyncClient(
            transport=transport,
            headers={
                "Authorization": f"Bearer {bearer_token}",
                "Content-Type": "application/json",
            },
            base_url=f"https://{host}",
            follow_redirects=False,
        )

    return patch(
        "app.agents.tools.personal_app_base._build_http_client",
        side_effect=factory,
    )


@pytest.fixture(autouse=True)
def _fail_on_real_network_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee tests fail immediately if any real outbound HTTP request is attempted."""
    original_send = httpx.AsyncClient.send

    async def guarded_send(
        self: httpx.AsyncClient, request: httpx.Request, *args: Any, **kwargs: Any
    ) -> httpx.Response:
        transport = getattr(self, "_transport", None)
        if not isinstance(transport, httpx.MockTransport | httpx.ASGITransport):
            raise AssertionError(
                f"Unexpected real outbound network request blocked: {request.method} {request.url}"
            )
        return await original_send(self, request, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", guarded_send)


class TestGitHubIntentPatterns:
    """Verify deterministic GitHub intent classification on all Phase 2 & 3 prompts."""

    @pytest.mark.parametrize(
        ("prompt", "expected_type", "expected_docs", "expected_account"),
        [
            ("Search my GitHub repositories.", "repositories", False, True),
            ("Find repositories in my account.", "repositories", False, True),
            ("Find my AI/ML/RAG projects.", "repositories", False, True),
            ("Search my GitHub issues.", "issues", False, True),
            ("Find my pull requests.", "issues", False, True),
            ("Search repositories I have access to.", "repositories", False, True),
            ("Explore my connected GitHub account.", "repositories", False, True),
            (
                "Search my GitHub repositories for RAG projects.",
                "repositories",
                False,
                True,
            ),
            (
                "Find repositories related to machine learning.",
                "repositories",
                False,
                False,
            ),
            ("Find AI agents implemented in Python.", "repositories", False, False),
            ("Search for repositories using LangGraph.", "repositories", False, False),
            ("Find my repositories related to FastAPI.", "repositories", False, True),
            ("Find issues in my connected GitHub account.", "issues", False, True),
            (
                "Search my connected GitHub account for repositories related to AI, machine learning, RAG, or GenAI.",
                "repositories",
                False,
                True,
            ),
            (
                "Find AI repositories on my GitHub and compare them with my uploaded project documentation.",
                "repositories",
                True,
                True,
            ),
        ],
    )
    def test_phase2_github_prompts_detected(
        self,
        prompt: str,
        expected_type: str,
        expected_docs: bool,
        expected_account: bool,
    ) -> None:
        intent = analyze_github_intent(prompt)
        assert intent is not None
        assert intent.search_type == expected_type
        assert intent.wants_documents is expected_docs
        assert intent.account_only is expected_account

    @pytest.mark.parametrize(
        "doc_prompt",
        [
            "What does my uploaded document say about microorganisms?",
            "What does my uploaded document say?",
            "Summarize my PDF.",
            "Search my uploaded notes.",
        ],
    )
    def test_document_question_not_treated_as_github(self, doc_prompt: str) -> None:
        assert analyze_github_intent(doc_prompt) is None

    def test_github_repo_formatter_preserves_returned_fields_only(self) -> None:
        full_item = _parse_github_repo(
            {
                "id": 999,
                "name": "rag-core",
                "full_name": "octo/rag-core",
                "owner": {"login": "octo"},
                "html_url": "https://github.com/octo/rag-core",
                "description": "RAG framework",
                "stargazers_count": 55,
                "forks_count": 12,
                "language": "Python",
                "updated_at": "2026-11-28T10:00:00Z",
                "private": False,
            }
        )
        assert full_item is not None
        assert full_item.extra_metadata["owner"] == "octo"
        assert full_item.extra_metadata["forks"] == 12
        assert full_item.extra_metadata["stars"] == 55
        assert full_item.extra_metadata["language"] == "Python"
        assert full_item.extra_metadata["updated_at"] == "2026-11-28T10:00:00Z"
        assert "Owner: octo" in full_item.excerpt
        assert "Forks: 12" in full_item.excerpt
        assert "Updated: 2026-11-28T10:00:00Z" in full_item.excerpt

        minimal_item = _parse_github_repo(
            {
                "id": 1000,
                "name": "minimal",
                "full_name": "minimal",
            }
        )
        assert minimal_item is not None
        assert "stars" not in (minimal_item.extra_metadata or {})
        assert "forks" not in (minimal_item.extra_metadata or {})
        assert "language" not in (minimal_item.extra_metadata or {})
        assert "unknown" not in minimal_item.excerpt
        assert minimal_item.source_url is None

    def test_sanitize_tool_parameters_redacts_secrets(self) -> None:
        cleaned = sanitize_tool_parameters(
            {
                "query": "AI RAG",
                "access_token": "ghp_super_secret_token",
                "authorization": "Bearer abc",
                "api_key": "secret-key",
            }
        )
        assert cleaned["query"] == "AI RAG"
        assert cleaned["access_token"] == "[REDACTED]"
        assert cleaned["authorization"] == "[REDACTED]"
        assert cleaned["api_key"] == "[REDACTED]"


class TestGitHubAgentRouting:
    """Offline mocked regression suite for GitHub Agent routing (Tests A–F)."""

    @pytest.mark.asyncio
    async def test_a_github_routing_ignores_misleading_llm_plan_and_avoids_semantic_search(
        self,
        db_session: AsyncSession,
        client: AsyncClient,
    ) -> None:
        """Test A: GitHub query invokes github_search cleanly and never invokes semantic_search."""
        agent_metrics.reset()
        user_id, auth_token = await _register_and_login(client, "gh_test_a@example.com")
        await OAuthVaultService().store_tokens(
            db=db_session,
            user_id=user_id,
            provider="github",
            access_token="gho_mock_user_a_token",
            scopes=["repo"],
        )
        await db_session.commit()

        user_repos = [
            {
                "id": 101,
                "name": "nexus-rag-assistant",
                "full_name": "devuser/nexus-rag-assistant",
                "html_url": "https://github.com/devuser/nexus-rag-assistant",
                "description": "Enterprise AI & RAG assistant using GenAI",
                "stargazers_count": 42,
                "language": "Python",
                "private": True,
                "updated_at": "2026-11-01T00:00:00Z",
            },
            {
                "id": 102,
                "name": "cooking-recipes",
                "full_name": "devuser/cooking-recipes",
                "html_url": "https://github.com/devuser/cooking-recipes",
                "description": "Pasta recipes",
                "stargazers_count": 2,
                "language": "Markdown",
                "private": False,
                "updated_at": "2026-10-01T00:00:00Z",
            },
        ]
        transport = _build_mock_github_transport(
            {"gho_mock_user_a_token": user_repos},
            {"gho_mock_user_a_token": "devuser"},
        )

        # Even if the mocked LLM mistakenly proposes semantic_search on intent classification,
        # deterministic routing strips semantic_search and forces github_search.
        mock_llm = AsyncMock()
        mock_llm.generate_response = AsyncMock(
            side_effect=[
                ('[{"tool_id": "semantic_search", "parameters": {"query": "AI"}}]', {}),
                (
                    "<reasoning>Checked GitHub repos.</reasoning>\n"
                    "Found your AI/RAG repository: **devuser/nexus-rag-assistant** [1].",
                    {"prompt_tokens": 50, "completion_tokens": 20},
                ),
            ]
        )
        mock_semantic = AsyncMock(
            side_effect=AssertionError("semantic_search must not be called")
        )

        with ExitStack() as stack:
            stack.enter_context(_patch_github_http_client(transport))
            stack.enter_context(
                patch(
                    "app.agents.agent_service.get_llm_provider",
                    return_value=mock_llm,
                )
            )
            stack.enter_context(
                patch(
                    "app.agents.tools.semantic_search.RetrievalService.search_semantic",
                    new=mock_semantic,
                )
            )

            resp = await client.post(
                "/api/v1/agent/chat",
                json={
                    "question": (
                        "Search my connected GitHub account for repositories related to "
                        "AI, machine learning, RAG, or GenAI."
                    )
                },
                headers={"Authorization": f"Bearer {auth_token}"},
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["total_tool_calls"] == 1
        assert body["tool_calls"][0]["tool_id"] == "github_search"
        assert body["tool_calls"][0]["success"] is True
        assert body["tool_calls"][0]["execution_mode"] == "mock"
        assert "nexus-rag-assistant" in body["final_answer"]
        assert "Microorganisms" not in body["final_answer"]
        assert len(body["retrieved_documents"]) == 1
        assert body["retrieved_documents"][0]["provider"] == "github"
        assert mock_semantic.await_count == 0

        # Verify observability recorded github_search accurately (never collapsed to 'other')
        snap = agent_metrics.get_snapshot()
        assert snap["tool_calls_total"].get("github_search:success", 0) >= 1
        assert snap["tool_calls_total"].get("semantic_search:success", 0) == 0

    @pytest.mark.asyncio
    async def test_a_github_routing_when_llm_fails_never_falls_back_to_documents(
        self,
        db_session: AsyncSession,
    ) -> None:
        """Even when intent LLM fails with 503/LLMProviderError, GitHub queries use github_search."""
        user, _, _ = await _create_user_with_env_doc(
            db_session, "gh_llm_fail@example.com"
        )
        await OAuthVaultService().store_tokens(
            db=db_session,
            user_id=user.id,
            provider="github",
            access_token="gho_mock_token_resilient",
            scopes=["repo"],
        )
        await db_session.commit()

        repos = [
            {
                "id": 201,
                "name": "genai-agent-kit",
                "full_name": "dev/genai-agent-kit",
                "html_url": "https://github.com/dev/genai-agent-kit",
                "description": "Machine learning and GenAI tools",
                "stargazers_count": 10,
                "language": "Python",
                "private": False,
                "updated_at": "2026-11-15T00:00:00Z",
            }
        ]
        transport = _build_mock_github_transport({"gho_mock_token_resilient": repos})
        failing_llm = AsyncMock()
        failing_llm.generate_response = AsyncMock(
            side_effect=LLMProviderError("Mocked upstream 503")
        )
        mock_semantic = AsyncMock(
            side_effect=AssertionError("semantic_search must not be called")
        )

        with ExitStack() as stack:
            stack.enter_context(_patch_github_http_client(transport))
            stack.enter_context(
                patch(
                    "app.agents.agent_service.get_llm_provider",
                    return_value=failing_llm,
                )
            )
            stack.enter_context(
                patch(
                    "app.agents.tools.semantic_search.RetrievalService.search_semantic",
                    new=mock_semantic,
                )
            )

            res = await AgentService().run(
                db=db_session,
                question="Find my AI/ML/RAG projects.",
                user_id=user.id,
            )

        assert len(res.tool_call_records) == 1
        assert res.tool_call_records[0].tool_id == "github_search"
        assert res.tool_call_records[0].result.success is True
        assert "Based on the retrieved GitHub results:" in res.final_answer
        assert "genai-agent-kit" in res.final_answer
        assert "Microorganisms" not in res.final_answer
        assert "Environmental_Science.pdf" not in res.final_answer
        assert mock_semantic.await_count == 0

    @pytest.mark.asyncio
    async def test_b_normal_document_question_routes_to_semantic_search(
        self,
        db_session: AsyncSession,
    ) -> None:
        """Test B: Uploaded document queries use semantic_search and never invoke github_search."""
        user, doc, chunk = await _create_user_with_env_doc(
            db_session, "doc_only@example.com"
        )
        mock_llm = AsyncMock()
        mock_llm.generate_response = AsyncMock(
            side_effect=[
                (
                    '[{"tool_id": "semantic_search", "parameters": {"query": "microorganisms"}}]',
                    {},
                ),
                (
                    "<reasoning>Found document chunk.</reasoning>\n"
                    "Your uploaded document states microorganisms decompose organic matter [1].",
                    {"prompt_tokens": 30, "completion_tokens": 15},
                ),
            ]
        )
        mock_gh_fetch = AsyncMock(
            side_effect=AssertionError("github_search must not be invoked")
        )

        with ExitStack() as stack:
            stack.enter_context(
                patch(
                    "app.agents.agent_service.get_llm_provider",
                    return_value=mock_llm,
                )
            )
            stack.enter_context(
                patch(
                    "app.agents.tools.semantic_search.RetrievalService.search_semantic",
                    new=AsyncMock(return_value=[(chunk, doc, 0.91)]),
                )
            )
            stack.enter_context(
                patch.object(GitHubSearchTool, "_fetch", new=mock_gh_fetch)
            )

            res = await AgentService().run(
                db=db_session,
                question="What does my uploaded document say about microorganisms?",
                user_id=user.id,
            )

        assert res.success is True
        assert [r.tool_id for r in res.tool_call_records] == ["semantic_search"]
        assert "microorganisms" in res.final_answer.lower()
        assert mock_gh_fetch.await_count == 0

    @pytest.mark.asyncio
    async def test_c_mixed_request_runs_both_github_and_semantic_search(
        self,
        db_session: AsyncSession,
    ) -> None:
        """Test C: Mixed prompt runs both github_search and semantic_search cleanly separated."""
        user, doc, chunk = await _create_user_with_env_doc(
            db_session, "mixed_req@example.com"
        )
        await OAuthVaultService().store_tokens(
            db=db_session,
            user_id=user.id,
            provider="github",
            access_token="gho_mock_mixed",
            scopes=["repo"],
        )
        await db_session.commit()

        repos = [
            {
                "id": 301,
                "name": "eco-ai-pipeline",
                "full_name": "dev/eco-ai-pipeline",
                "html_url": "https://github.com/dev/eco-ai-pipeline",
                "description": "AI modeling for environmental monitoring",
                "stargazers_count": 7,
                "language": "Python",
                "private": False,
                "updated_at": "2026-11-10T00:00:00Z",
            }
        ]
        transport = _build_mock_github_transport({"gho_mock_mixed": repos})

        # Even if mock LLM returns only semantic_search, mixed guard preserves both tools.
        mock_llm = AsyncMock()
        mock_llm.generate_response = AsyncMock(
            side_effect=[
                (
                    '[{"tool_id": "semantic_search", "parameters": {"query": "project documentation"}}]',
                    {},
                ),
                (
                    "<reasoning>Compared GitHub repo [1] and uploaded doc [2].</reasoning>\n"
                    "GitHub repo eco-ai-pipeline [1] aligns with wetland ecology docs [2].",
                    {"prompt_tokens": 60, "completion_tokens": 25},
                ),
            ]
        )

        with ExitStack() as stack:
            stack.enter_context(_patch_github_http_client(transport))
            stack.enter_context(
                patch(
                    "app.agents.agent_service.get_llm_provider",
                    return_value=mock_llm,
                )
            )
            stack.enter_context(
                patch(
                    "app.agents.tools.semantic_search.RetrievalService.search_semantic",
                    new=AsyncMock(return_value=[(chunk, doc, 0.88)]),
                )
            )

            res = await AgentService().run(
                db=db_session,
                question=(
                    "Find AI repositories on my GitHub and compare them with "
                    "my uploaded project documentation."
                ),
                user_id=user.id,
            )

        assert res.success is True
        tool_ids = [r.tool_id for r in res.tool_call_records]
        assert "github_search" in tool_ids
        assert "semantic_search" in tool_ids
        assert len(res.tool_call_records) == 2
        providers = {item["provider"] for item in (res.retrieved_documents or [])}
        assert providers == {"github", "internal_rag"}

    @pytest.mark.asyncio
    async def test_d_github_disconnected_returns_honest_message_without_doc_fallback(
        self,
        db_session: AsyncSession,
    ) -> None:
        """Test D: Disconnected GitHub returns connection-required message and never falls back."""
        user, _, _ = await _create_user_with_env_doc(
            db_session, "gh_disconnected@example.com"
        )
        mock_semantic = AsyncMock(
            side_effect=AssertionError(
                "semantic_search must not run on disconnected GitHub"
            )
        )
        mock_llm = AsyncMock()
        mock_llm.generate_response = AsyncMock(
            side_effect=AssertionError(
                "Final LLM must not synthesize fake GitHub answer on terminal disconnect"
            )
        )

        with (
            patch("app.agents.agent_service.get_llm_provider", return_value=mock_llm),
            patch(
                "app.agents.tools.semantic_search.RetrievalService.search_semantic",
                new=mock_semantic,
            ),
        ):
            res = await AgentService().run(
                db=db_session,
                question="Search my connected GitHub account for AI repositories.",
                user_id=user.id,
            )

        assert res.success is False
        assert len(res.tool_call_records) == 1
        assert res.tool_call_records[0].tool_id == "github_search"
        assert res.tool_call_records[0].result.success is False
        assert res.tool_call_records[0].retries == 0
        assert "connect" in res.final_answer.lower()
        assert "github" in res.final_answer.lower()
        assert not res.retrieved_documents
        assert not res.citations
        assert "Microorganisms" not in res.final_answer
        assert mock_semantic.await_count == 0

    @pytest.mark.asyncio
    async def test_e_github_api_failure_handled_honestly_without_doc_fallback(
        self,
        db_session: AsyncSession,
    ) -> None:
        """Test E: Mocked GitHub HTTP 500 fails cleanly with zero fake repos or doc fallback."""
        user, _, _ = await _create_user_with_env_doc(
            db_session, "gh_api_500@example.com"
        )
        secret_tok = "gho_must_never_leak_in_errors_xyz"
        await OAuthVaultService().store_tokens(
            db=db_session,
            user_id=user.id,
            provider="github",
            access_token=secret_tok,
            scopes=["repo"],
        )
        await db_session.commit()

        transport = _build_mock_github_transport({}, force_status=500)
        mock_semantic = AsyncMock(
            side_effect=AssertionError("semantic_search must not run when GitHub fails")
        )

        with ExitStack() as stack:
            stack.enter_context(_patch_github_http_client(transport))
            stack.enter_context(
                patch(
                    "app.agents.agent_service.get_llm_provider",
                    side_effect=RuntimeError("Offline"),
                )
            )
            stack.enter_context(
                patch(
                    "app.agents.tools.semantic_search.RetrievalService.search_semantic",
                    new=mock_semantic,
                )
            )

            res = await AgentService().run(
                db=db_session,
                question="Search my GitHub repositories.",
                user_id=user.id,
            )

        assert res.success is False
        assert len(res.tool_call_records) == 1
        assert res.tool_call_records[0].tool_id == "github_search"
        assert res.tool_call_records[0].result.success is False
        assert "HTTP 500" in (res.error_message or "")
        assert "github search failed" in res.final_answer.lower()
        assert secret_tok not in res.final_answer
        assert secret_tok not in (res.error_message or "")
        assert secret_tok not in json.dumps(res.tool_call_records[0].parameters)
        assert not res.retrieved_documents
        assert "Microorganisms" not in res.final_answer
        assert mock_semantic.await_count == 0

    @pytest.mark.asyncio
    async def test_f_multi_user_github_isolation_and_zero_token_leakage(
        self,
        db_session: AsyncSession,
        client: AsyncClient,
    ) -> None:
        """Test F: User A sees only User A's repos; User B sees only User B's repos."""
        user_a_id, token_a_jwt = await _register_and_login(
            client, "gh_isolation_a@example.com"
        )
        user_b_id, token_b_jwt = await _register_and_login(
            client, "gh_isolation_b@example.com"
        )

        gh_token_a = "gho_secret_token_user_A_999"
        gh_token_b = "gho_secret_token_user_B_888"

        vault = OAuthVaultService()
        await vault.store_tokens(
            db=db_session,
            user_id=user_a_id,
            provider="github",
            access_token=gh_token_a,
            scopes=["repo"],
        )
        await vault.store_tokens(
            db=db_session,
            user_id=user_b_id,
            provider="github",
            access_token=gh_token_b,
            scopes=["repo"],
        )
        await db_session.commit()

        repos_a = [
            {
                "id": 701,
                "name": "alpha-private-rag",
                "full_name": "alice/alpha-private-rag",
                "html_url": "https://github.com/alice/alpha-private-rag",
                "description": "Alice private RAG project",
                "stargazers_count": 3,
                "language": "Python",
                "private": True,
                "updated_at": "2026-11-20T00:00:00Z",
            }
        ]
        repos_b = [
            {
                "id": 702,
                "name": "beta-private-ml",
                "full_name": "bob/beta-private-ml",
                "html_url": "https://github.com/bob/beta-private-ml",
                "description": "Bob private ML project",
                "stargazers_count": 8,
                "language": "Python",
                "private": True,
                "updated_at": "2026-11-21T00:00:00Z",
            }
        ]
        transport = _build_mock_github_transport(
            {gh_token_a: repos_a, gh_token_b: repos_b},
            {gh_token_a: "alice", gh_token_b: "bob"},
        )

        with ExitStack() as stack:
            stack.enter_context(_patch_github_http_client(transport))
            stack.enter_context(
                patch(
                    "app.agents.agent_service.get_llm_provider",
                    side_effect=RuntimeError("Offline fallback answer"),
                )
            )

            resp_a = await client.post(
                "/api/v1/agent/chat",
                json={"question": "Find repositories in my account."},
                headers={"Authorization": f"Bearer {token_a_jwt}"},
            )
            resp_b = await client.post(
                "/api/v1/agent/chat",
                json={"question": "Find repositories in my account."},
                headers={"Authorization": f"Bearer {token_b_jwt}"},
            )

        assert resp_a.status_code == 200
        assert resp_b.status_code == 200

        text_a = resp_a.text
        text_b = resp_b.text

        assert "alice/alpha-private-rag" in text_a
        assert "bob/beta-private-ml" not in text_a
        assert "bob/beta-private-ml" in text_b
        assert "alice/alpha-private-rag" not in text_b

        assert gh_token_a not in text_a and gh_token_b not in text_a
        assert gh_token_a not in text_b and gh_token_b not in text_b

    @pytest.mark.asyncio
    async def test_zero_matching_repos_reports_empty_without_doc_fallback(
        self,
        db_session: AsyncSession,
    ) -> None:
        """Connected GitHub returning 0 matching repos reports no match cleanly without doc fallback."""
        user, _, _ = await _create_user_with_env_doc(
            db_session, "gh_zero_repos@example.com"
        )
        await OAuthVaultService().store_tokens(
            db=db_session,
            user_id=user.id,
            provider="github",
            access_token="gho_zero_match_token",
            scopes=["repo"],
        )
        await db_session.commit()

        repos = [
            {
                "id": 801,
                "name": "blog-template",
                "full_name": "dev/blog-template",
                "html_url": "https://github.com/dev/blog-template",
                "description": "Personal Hugo blog",
            }
        ]
        transport = _build_mock_github_transport(
            {"gho_zero_match_token": repos}, {"gho_zero_match_token": "dev"}
        )
        mock_semantic = AsyncMock(
            side_effect=AssertionError("semantic_search must not run on 0 GitHub hits")
        )

        with ExitStack() as stack:
            stack.enter_context(_patch_github_http_client(transport))
            stack.enter_context(
                patch(
                    "app.agents.agent_service.get_llm_provider",
                    side_effect=RuntimeError("Offline"),
                )
            )
            stack.enter_context(
                patch(
                    "app.agents.tools.semantic_search.RetrievalService.search_semantic",
                    new=mock_semantic,
                )
            )
            res = await AgentService().run(
                db=db_session,
                question="Search my GitHub repositories for quantum-computing.",
                user_id=user.id,
            )

        assert res.tool_call_records[0].tool_id == "github_search"
        assert res.tool_call_records[0].result.success is True
        assert res.tool_call_records[0].result.output == []
        assert "0 matching" in res.final_answer
        assert "No matching repositories were found" in res.final_answer
        assert not res.retrieved_documents
        assert "Microorganisms" not in res.final_answer
        assert mock_semantic.await_count == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("failure_kind", "exc_obj", "expected_hint"),
        [
            ("retrieval_error", RuntimeError("Vault DB read failed"), "retrieve"),
            ("decryption_error", DecryptionError("GCM tag mismatch"), "decrypt"),
        ],
    )
    async def test_token_retrieval_and_decryption_failures_handled_safely(
        self,
        db_session: AsyncSession,
        failure_kind: str,
        exc_obj: Exception,
        expected_hint: str,
    ) -> None:
        """Vault retrieval or AES decryption failures fail cleanly with retries=0 and no doc fallback."""
        user, _, _ = await _create_user_with_env_doc(
            db_session, f"gh_{failure_kind}@example.com"
        )
        mock_semantic = AsyncMock(
            side_effect=AssertionError("semantic_search must not substitute")
        )
        mock_llm = AsyncMock()
        mock_llm.generate_response = AsyncMock(
            side_effect=[
                (
                    '[{"tool_id": "semantic_search", "parameters": {"query": "repos"}}]',
                    {},
                ),
                AssertionError(
                    "Final LLM must not synthesize answer on token retrieval/decryption failure"
                ),
            ]
        )

        with ExitStack() as stack:
            stack.enter_context(
                patch(
                    "app.agents.agent_service.get_llm_provider",
                    return_value=mock_llm,
                )
            )
            stack.enter_context(
                patch(
                    "app.agents.tools.personal_app_base._vault_service.get_decrypted_credentials",
                    new=AsyncMock(side_effect=exc_obj),
                )
            )
            stack.enter_context(
                patch(
                    "app.agents.tools.semantic_search.RetrievalService.search_semantic",
                    new=mock_semantic,
                )
            )
            res = await AgentService().run(
                db=db_session,
                question="Search my GitHub repositories.",
                user_id=user.id,
            )

        assert res.success is False
        assert len(res.tool_call_records) == 1
        rec = res.tool_call_records[0]
        assert rec.tool_id == "github_search"
        assert rec.result.success is False
        assert rec.retries == 0
        assert expected_hint in (rec.result.error or "").lower()
        assert "Microorganisms" not in res.final_answer
        assert mock_semantic.await_count == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("http_status", "expected_snippet"),
        [
            (401, "connect"),
            (403, "rate-limited"),
        ],
    )
    async def test_github_api_401_and_403_handled_honestly_without_doc_fallback(
        self,
        db_session: AsyncSession,
        http_status: int,
        expected_snippet: str,
    ) -> None:
        """GitHub 401/403 API errors fail honestly without fake data or document fallback."""
        user, _, _ = await _create_user_with_env_doc(
            db_session, f"gh_http_{http_status}@example.com"
        )
        await OAuthVaultService().store_tokens(
            db=db_session,
            user_id=user.id,
            provider="github",
            access_token=f"gho_token_{http_status}",
            scopes=["repo"],
        )
        await db_session.commit()

        transport = _build_mock_github_transport({}, force_status=http_status)
        mock_semantic = AsyncMock(
            side_effect=AssertionError("semantic_search must not substitute")
        )
        mock_llm = AsyncMock()
        mock_llm.generate_response = AsyncMock(
            side_effect=[
                (
                    '[{"tool_id": "semantic_search", "parameters": {"query": "repos"}}]',
                    {},
                ),
                AssertionError(
                    "Final LLM must not synthesize answer on GitHub API failure"
                ),
            ]
        )

        with ExitStack() as stack:
            stack.enter_context(_patch_github_http_client(transport))
            stack.enter_context(
                patch(
                    "app.agents.agent_service.get_llm_provider",
                    return_value=mock_llm,
                )
            )
            stack.enter_context(
                patch(
                    "app.agents.tools.semantic_search.RetrievalService.search_semantic",
                    new=mock_semantic,
                )
            )
            res = await AgentService().run(
                db=db_session,
                question="Search my GitHub repositories.",
                user_id=user.id,
            )

        assert res.success is False
        assert len(res.tool_call_records) == 1
        assert res.tool_call_records[0].tool_id == "github_search"
        assert res.tool_call_records[0].result.success is False
        assert res.tool_call_records[0].retries == 0
        assert expected_snippet in res.final_answer.lower()
        assert "Microorganisms" not in res.final_answer
        assert mock_semantic.await_count == 0
