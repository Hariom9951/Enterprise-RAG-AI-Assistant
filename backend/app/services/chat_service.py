"""
Enterprise RAG AI Assistant — Chat Service Layer
==================================================
Manages chat session lifecycle, memory budgeting, and token-streaming loops.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncGenerator
from datetime import datetime
from typing import Any

import tiktoken
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import settings
from app.models.chat_models import ChatMessage, ChatSession
from app.services.chat_history_service import chat_history_service
from app.services.llm_providers import (
    GEMINI_QUOTA_EXHAUSTED_MESSAGE,
    LLMProviderError,
    LLMQuotaExhaustedError,
    get_llm_provider,
    resolve_provider_and_model,
)
from app.services.rag_service import NO_CONTEXT_ABSTENTION_MESSAGE, RAGService
from app.services.retrieval_service import RetrievalService


def _build_citations_payload(included_chunks: list[Any]) -> list[dict[str, Any]]:
    citations = []
    for _idx, (chunk, doc, score, c_idx) in enumerate(included_chunks):
        doc_title = (
            getattr(doc, "original_filename", None)
            or getattr(doc, "stored_filename", None)
            or "Untitled Document"
        )
        citations.append(
            {
                "citation_index": c_idx,
                "chunk_id": str(chunk.id),
                "document_id": str(doc.id),
                "document_title": doc_title,
                "page_number": chunk.page_number,
                "section_title": chunk.section_title,
                "score": float(score),
                "text": chunk.text,
            }
        )
    return citations


def _format_sse_error_event(message: str) -> str:
    """Format single-line SSE error frame so embedded newlines cannot corrupt framing."""
    single_line = (
        " ".join(message.splitlines()).strip() or "Unexpected streaming error."
    )
    return f"event: error\ndata: {single_line}\n\n"


def _is_quota_exhausted_exception(exc: Exception) -> bool:
    if isinstance(exc, LLMQuotaExhaustedError):
        return True
    if isinstance(exc, LLMProviderError) and exc.is_quota_exhausted:
        return True
    return bool(getattr(exc, "is_quota_exhausted", False))


class ChatService:
    """
    Service layer coordinating conversational RAG state and streaming answers.
    """

    def __init__(self) -> None:
        self.retrieval_service = RetrievalService()
        self.rag_service = RAGService()
        try:
            self.tokenizer = tiktoken.get_encoding(settings.tokenizer_name)
        except Exception:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def _count_tokens(self, text: str) -> int:
        """Count tokens using tiktoken encoder."""
        return len(self.tokenizer.encode(text))

    async def create_session(
        self, db: AsyncSession, user_id: uuid.UUID, title: str | None = None
    ) -> ChatSession:
        """
        Initialize a new conversational workspace session.
        """
        session = ChatSession(
            id=uuid.uuid4(),
            user_id=user_id,
            title=title or "New Conversation",
        )
        db.add(session)
        await db.commit()
        await db.refresh(session)
        return session

    async def get_session(
        self, db: AsyncSession, session_id: uuid.UUID, user_id: uuid.UUID
    ) -> ChatSession | None:
        """
        Retrieve a chat session verify ownership.
        """
        stmt = select(ChatSession).where(
            ChatSession.id == session_id, ChatSession.user_id == user_id
        )
        res = await db.execute(stmt)
        return res.scalar_one_or_none()

    async def list_sessions(
        self, db: AsyncSession, user_id: uuid.UUID
    ) -> list[ChatSession]:
        """
        Fetch all chat sessions owned by the user.
        """
        stmt = (
            select(ChatSession)
            .where(ChatSession.user_id == user_id)
            .order_by(ChatSession.updated_at.desc())
        )
        res = await db.execute(stmt)
        return list(res.scalars().all())

    async def delete_session(
        self, db: AsyncSession, session_id: uuid.UUID, user_id: uuid.UUID
    ) -> bool:
        """
        Delete session and cascading messages logs.
        """
        session = await self.get_session(db, session_id, user_id)
        if not session:
            return False
        await db.delete(session)
        await db.commit()
        return True

    async def rename_session(
        self, db: AsyncSession, session_id: uuid.UUID, user_id: uuid.UUID, title: str
    ) -> ChatSession | None:
        """
        Rename chat session title.
        """
        session = await self.get_session(db, session_id, user_id)
        if not session:
            return None
        session.title = title
        await db.commit()
        await db.refresh(session)
        return session

    async def add_message(
        self,
        db: AsyncSession,
        session_id: uuid.UUID,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        tokens: dict[str, int] | None = None,
        latency: dict[str, int] | None = None,
        created_at: datetime | None = None,
    ) -> ChatMessage:
        """
        Create and persist a ChatMessage object inside the session.
        """
        msg = ChatMessage(
            id=uuid.uuid4(),
            session_id=session_id,
            role=role,
            content=content,
            citations=citations,
            tokens=tokens,
            latency=latency,
        )
        if created_at is not None:
            msg.created_at = created_at
        db.add(msg)
        # Update updated_at of the session
        await db.execute(
            update(ChatSession)
            .where(ChatSession.id == session_id)
            .values(updated_at=func.now())
        )
        await db.commit()
        await db.refresh(msg)
        return msg

    def _assemble_history_str(
        self,
        past_messages: list[ChatMessage],
        question: str,
        context_str: str,
    ) -> str:
        reserved_tokens = (
            self._count_tokens(question) + self._count_tokens(context_str) + 200
        )
        trimmed = chat_history_service.trim_history(
            messages=past_messages,
            max_turns=settings.chat_max_history,
            max_tokens=settings.chat_max_tokens,
            reserved_tokens=reserved_tokens,
        )
        return chat_history_service.format_history_for_prompt(trimmed, style="chat")

    async def execute_chat_stream(
        self,
        db: AsyncSession,
        session_id: uuid.UUID,
        user_id: uuid.UUID,
        question: str,
        provider_name: str | None = None,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_reranker: bool = True,
        threshold: float = 0.0,
        top_k: int = 5,
    ) -> AsyncGenerator[str, None]:
        """
        SSE Generator executing contextual grounding retrieval and streaming the LLM completion tokens.
        """
        start_total = time.perf_counter()

        # 1. Ownership & existence check
        session = await self.get_session(db, session_id, user_id)
        if not session:
            yield "event: error\ndata: Session not found or unauthorized\n\n"
            return

        # Auto rename title on first message
        if session.title == "New Conversation":
            truncated_title = question[:40] + "..." if len(question) > 40 else question
            session.title = truncated_title
            await db.commit()

        # 2. Persist User Message
        user_msg = await self.add_message(db, session_id, "user", question)

        # 3. Context Retrieval & Reranking
        start_retrieval = time.perf_counter()
        try:
            candidates = await self.retrieval_service.search_semantic(
                db=db,
                query_text=question,
                user_id=user_id,
                top_k=top_k * 2 if use_reranker else top_k,
                threshold=threshold or 0.0,
            )

            # Apply reranking
            if use_reranker and candidates:
                candidates = self.rag_service.reranker.rerank(question, candidates)[
                    :top_k
                ]

            # Token budgeted context assembly
            context_str, included_chunks = self.rag_service._assemble_context(
                candidates, max_tokens=settings.rag_max_context_tokens
            )
            citations = _build_citations_payload(included_chunks)
        except Exception as e:
            yield _format_sse_error_event(f"Retrieval failed: {e!s}")
            return

        retrieval_ms = int((time.perf_counter() - start_retrieval) * 1000)

        # Format citations payload list and yield first
        yield f"event: citations\ndata: {json.dumps(citations)}\n\n"

        # 4. Fetch Message history for context memory budgeting
        reserved_tokens = (
            self._count_tokens(question) + self._count_tokens(context_str) + 200
        )
        past_messages = await chat_history_service.get_bounded_history_for_session(
            db=db,
            session_id=session_id,
            user_id=user_id,
            exclude_message_id=user_msg.id,
            max_turns=settings.chat_max_history,
            max_tokens=settings.chat_max_tokens,
            reserved_tokens=reserved_tokens,
        )
        history_str = chat_history_service.format_history_for_prompt(
            past_messages, style="chat"
        )

        # Clean no-context abstention when neither document chunks nor conversation history exist
        if not included_chunks and not past_messages:
            abstention_msg = NO_CONTEXT_ABSTENTION_MESSAGE
            yield f"event: token\ndata: {json.dumps(abstention_msg)}\n\n"

            tokens_log = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            total_ms = int((time.perf_counter() - start_total) * 1000)
            latency_log = {
                "total_ms": total_ms,
                "retrieval_ms": retrieval_ms,
                "llm_ms": 0,
            }
            asst_msg = await self.add_message(
                db,
                session_id,
                "assistant",
                abstention_msg,
                citations=[],
                tokens=tokens_log,
                latency=latency_log,
            )
            done_payload = {
                "message_id": str(asst_msg.id),
                "session_id": str(session_id),
                "latency": latency_log,
                "tokens": tokens_log,
                "quota_exhausted": False,
            }
            yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"
            return

        # 5. Prompt assembly
        system_prompt = (
            "You are a helpful, professional Enterprise AI assistant. "
            "Use the provided context passages below to answer the user's question, taking the conversation history into account. "
            "Follow these strict directives:\n"
            "1. Base your answer ONLY on the provided context passages. Do not use external knowledge.\n"
            "2. If the context does not contain the answer, state: 'I am sorry, but I do not have that information in my documents.'\n"
            "3. Cite your sources using bracketed indices (e.g., [1], [2]) at the end of statements where the facts are used.\n\n"
            f"--- Context ---\n{context_str}"
        )

        user_prompt = ""
        if history_str:
            user_prompt += f"--- Conversation History ---\n{history_str}\n"
        user_prompt += f"--- Current Question ---\nUser: {question}"

        # 6. Stream LLM answer
        prov_name = (provider_name or settings.llm_provider or "gemini").strip().lower()
        temp = temperature if temperature is not None else settings.rag_temperature
        max_out = (
            max_tokens if max_tokens is not None else settings.rag_max_output_tokens
        )

        start_llm = time.perf_counter()
        full_answer_list = []
        is_quota_error = False
        quota_error_msg = GEMINI_QUOTA_EXHAUSTED_MESSAGE
        try:
            prov_name, mod_name = resolve_provider_and_model(provider_name, model_name)
            provider = get_llm_provider(prov_name, model=mod_name)
            async for token in provider.generate_response_stream(
                system_prompt, user_prompt, temperature=temp, max_tokens=max_out
            ):
                full_answer_list.append(token)
                yield f"event: token\ndata: {json.dumps(token)}\n\n"
        except Exception as e:
            if _is_quota_exhausted_exception(e):
                is_quota_error = True
                if isinstance(e, LLMProviderError) and e.message:
                    quota_error_msg = e.message
            else:
                err_text = (
                    e.message
                    if isinstance(e, LLMProviderError)
                    else f"LLM Streaming generation failed: {e!s}"
                )
                yield _format_sse_error_event(err_text)
                return

        llm_ms = int((time.perf_counter() - start_llm) * 1000)

        if is_quota_error:
            full_answer = quota_error_msg
            yield _format_sse_error_event(quota_error_msg)
        else:
            full_answer = "".join(full_answer_list)
            if not full_answer.strip():
                provider_label = "Groq" if prov_name == "groq" else "Google Gemini"
                yield _format_sse_error_event(
                    f"{provider_label} returned an empty response. Please verify the selected model and try again."
                )
                return

        # 7. Aggregate Token Billing & latency details and persist assistant message
        if is_quota_error:
            prompt_tok = 0
            comp_tok = 0
        else:
            prompt_tok = self._count_tokens(system_prompt) + self._count_tokens(
                user_prompt
            )
            comp_tok = self._count_tokens(full_answer)
        tokens_log = {
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "total_tokens": prompt_tok + comp_tok,
        }
        total_ms = int((time.perf_counter() - start_total) * 1000)
        latency_log = {
            "total_ms": total_ms,
            "retrieval_ms": retrieval_ms,
            "llm_ms": llm_ms,
        }

        # Persist assistant message in DB (preserving already-retrieved citations!)
        asst_msg = await self.add_message(
            db,
            session_id,
            "assistant",
            full_answer,
            citations=citations,
            tokens=tokens_log,
            latency=latency_log,
        )

        done_payload = {
            "message_id": str(asst_msg.id),
            "session_id": str(session_id),
            "latency": latency_log,
            "tokens": tokens_log,
            "quota_exhausted": is_quota_error,
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"
