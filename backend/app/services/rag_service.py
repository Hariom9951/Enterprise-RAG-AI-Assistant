"""
Enterprise RAG AI Assistant — RAG Service
==========================================
Implements the core RAG pipeline: retrieval, context budgeting, reranking,
prompt template construction, LLM generation, citation generation, and DB logging.
"""

from __future__ import annotations

import datetime
import re
import time
import uuid
from typing import Any

import numpy as np
import tiktoken
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import settings
from app.core.logging import logger
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.rag_query import RagQuery
from app.services.llm_providers import (
    GEMINI_QUOTA_EXHAUSTED_MESSAGE,
    LLMProviderError,
    LLMQuotaExhaustedError,
    get_llm_provider,
    resolve_provider_and_model,
)
from app.services.retrieval_service import RetrievalService

NO_CONTEXT_ABSTENTION_MESSAGE = (
    "I could not find any relevant information in your uploaded documents "
    "to answer this question."
)


class Reranker:
    """
    Optional reranking layer that scores chunk candidates using:
      - Raw vector similarity score (70%)
      - Document freshness (20%) via exponential time decay
      - Metadata priority weighting (10%)
    """

    def rerank(
        self,
        query: str,
        results: list[tuple[Chunk, Document, float]],
    ) -> list[tuple[Chunk, Document, float]]:
        if not results:
            return []

        reranked_results = []
        now = datetime.datetime.now(datetime.UTC)

        for chunk, doc, score in results:
            # 1. Document Freshness (20%)
            # Calculate hours since the document was uploaded.
            # Convert doc.created_at to timezone-aware UTC if needed; guard None on cached/mock docs.
            doc_created = getattr(doc, "created_at", None)
            if doc_created is None:
                freshness_weight = 0.5
            else:
                if doc_created.tzinfo is None:
                    doc_created = doc_created.replace(tzinfo=datetime.UTC)
                hours_old = max(0.0, (now - doc_created).total_seconds() / 3600.0)
                # Decay factor with a half-life of ~30 days (720 hours)
                freshness_weight = float(np.exp(-hours_old / 720.0))

            # 2. Metadata Weighting (10%)
            meta_weight = 0.0
            if chunk.chunk_metadata:
                verified = chunk.chunk_metadata.get("verified")
                priority = chunk.chunk_metadata.get("priority")
                importance = chunk.chunk_metadata.get("importance")

                if verified is True or str(verified).lower() == "true":
                    meta_weight = 1.0
                elif str(priority).lower() == "high":
                    meta_weight = 1.0
                elif str(importance).lower() == "critical":
                    meta_weight = 1.0

            # Combined score calculation
            reranked_score = (
                (score * 0.7) + (freshness_weight * 0.2) + (meta_weight * 0.1)
            )
            reranked_results.append((chunk, doc, float(reranked_score)))

        # Sort descending by the calculated reranked score
        reranked_results.sort(key=lambda x: x[2], reverse=True)
        return reranked_results


class RAGService:
    """
    Main RAG pipeline service orchestration class.
    """

    SYSTEM_PROMPT_TEMPLATE = (
        "You are a professional, helpful Enterprise AI Assistant.\n"
        "Analyze the user's question using ONLY the context passages below.\n"
        "Directives:\n"
        "1. Answer naturally, summarizing and reasoning over the retrieved context.\n"
        "2. Avoid hallucinations and do not use outside knowledge.\n"
        "3. If the context only partially supports the answer, clearly state what is supported and what is not, but answer to the best extent possible using the context. Do NOT simply say 'I don't have enough information' or refuse to answer.\n"
        "4. Always cite sources by appending the corresponding chunk index in brackets (e.g., [1], [2]) at the end of sentences where facts are drawn from that chunk.\n\n"
        "Context Passages:\n"
        "{context_str}\n"
    )

    USER_PROMPT_TEMPLATE = "User Question: {question}\n" "Answer:"

    def __init__(self) -> None:
        self.retrieval_service = RetrievalService()
        self.reranker = Reranker()
        try:
            self.tokenizer = tiktoken.get_encoding(settings.tokenizer_name)
        except Exception:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def _count_tokens(self, text: str) -> int:
        """Count tokens in a string using tiktoken."""
        return len(self.tokenizer.encode(text))

    def _assemble_context(
        self,
        chunks: list[tuple[Chunk, Document, float]],
        max_tokens: int,
    ) -> tuple[str, list[tuple[Chunk, Document, float, int]]]:
        """
        Builds a token-budgeted context string while tracking indices for citation lookup.
        """
        current_tokens = 0
        context_blocks = []
        included_chunks = []

        for idx, (chunk, doc, score) in enumerate(chunks):
            # Format block text for LLM
            block = (
                f"--- Chunk [{idx + 1}] ---\n"
                f"Document: {doc.original_filename} (ID: {doc.id})\n"
                f"Page: {chunk.page_number}\n"
            )
            if chunk.section_title:
                block += f"Section: {chunk.section_title}\n"
            block += f"Content: {chunk.text}\n\n"

            # Check token counts
            block_tokens = self._count_tokens(block)
            if current_tokens + block_tokens > max_tokens:
                # Token budget reached, skip remaining chunks
                break

            current_tokens += block_tokens
            context_blocks.append(block)
            # Store chunk with its 1-indexed RAG index
            included_chunks.append((chunk, doc, score, idx + 1))

        context_str = "".join(context_blocks)
        return context_str, included_chunks

    def _generate_citations(
        self,
        answer_text: str,
        included_chunks: list[tuple[Chunk, Document, float, int]],
    ) -> list[dict[str, Any]]:
        """
        Parses chunk citation brackets (e.g. [1], [2]) from LLM response text
        and maps them to document metadata references.
        """
        # Find all brackets containing digits, e.g. [1]
        matches = re.findall(r"\[(\d+)\]", answer_text)
        cited_indices = sorted(list(set(int(m) for m in matches)))

        citations = []
        for idx in cited_indices:
            # Match 1-indexed citation pointer back to the chunk tuple
            match = next((item for item in included_chunks if item[3] == idx), None)
            if match:
                chunk, doc, score, _ = match
                citations.append(
                    {
                        "citation_index": idx,
                        "chunk_id": str(chunk.id),
                        "document_id": str(doc.id),
                        "document_title": doc.original_filename,
                        "page_number": chunk.page_number,
                        "section_title": chunk.section_title,
                        "text": chunk.text,
                        "score": score,
                    }
                )
        return citations

    async def execute_rag(
        self,
        db: AsyncSession,
        question: str,
        user_id: uuid.UUID,
        top_k: int | None = None,
        threshold: float = 0.0,
        filters: dict[str, Any] | None = None,
        use_reranker: bool = True,
        provider_name: str | None = None,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """
        Orchestrate retrieval, context budget slicing, LLM call, citation lookup, and metric logging.
        """
        start_time = time.perf_counter()
        t_k = top_k or settings.rag_top_k
        p_name, m_name = resolve_provider_and_model(provider_name, model_name)

        # 1. Retrieval (Semantic/Hybrid search)
        retrieval_start = time.perf_counter()
        # Retrieve slightly more than top-k if reranking is enabled
        fetch_limit = t_k * 2 if use_reranker else t_k
        raw_chunks = await self.retrieval_service.execute_search(
            db=db,
            query_text=question,
            user_id=user_id,
            top_k=fetch_limit,
            threshold=threshold,
            search_type="hybrid",
            filters=filters,
            normalize_scores=True,
        )
        retrieval_latency = int((time.perf_counter() - retrieval_start) * 1000)

        # 2. Reranking (optional)
        if use_reranker and raw_chunks:
            chunks = self.reranker.rerank(question, raw_chunks)[:t_k]
        else:
            chunks = raw_chunks[:t_k]

        # Calculate average similarity as confidence indicator
        confidence_score = float(np.mean([c[2] for c in chunks])) if chunks else 0.0

        # 3. Clean no-context abstention: skip LLM invocation when no relevant chunks exist
        if not chunks:
            answer_text = NO_CONTEXT_ABSTENTION_MESSAGE
            citations: list[dict[str, Any]] = []
            formatted_chunks: list[dict[str, Any]] = []
            token_usage = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
            llm_latency = 0
            total_latency = int((time.perf_counter() - start_time) * 1000)

            log_entry = RagQuery(
                user_id=user_id,
                query_text=question[:1020],
                answer_text=answer_text,
                provider=p_name.upper(),
                model_name=m_name,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                latency_ms=total_latency,
                confidence_score=0.0,
                citations=[],
            )
            db.add(log_entry)
            await db.commit()

            return {
                "answer": answer_text,
                "citations": citations,
                "retrieved_chunks": formatted_chunks,
                "confidence_score": 0.0,
                "latency": {
                    "total_ms": total_latency,
                    "retrieval_ms": retrieval_latency,
                    "llm_ms": llm_latency,
                },
                "tokens_used": token_usage,
                "model_name": m_name,
                "provider": p_name.upper(),
            }

        # 4. Context Assembly
        context_str, included_chunks = self._assemble_context(
            chunks=chunks,
            max_tokens=settings.rag_max_context_tokens,
        )

        # 4. Prompt Construction
        system_prompt = self.SYSTEM_PROMPT_TEMPLATE.format(context_str=context_str)
        user_prompt = self.USER_PROMPT_TEMPLATE.format(question=question)

        # 5. LLM Invocation
        llm_start = time.perf_counter()
        llm_provider = get_llm_provider(p_name, model=m_name)

        quota_notice: str | None = None
        try:
            answer_text, token_usage = await llm_provider.generate_response(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=settings.rag_temperature,
                max_tokens=settings.rag_max_output_tokens,
            )
        except LLMQuotaExhaustedError as lqe:
            logger.warning(
                "RAG LLM quota exhausted. Preserving retrieved citations with user notice."
            )
            quota_notice = lqe.message or GEMINI_QUOTA_EXHAUSTED_MESSAGE
            answer_text = quota_notice
            token_usage = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        except LLMProviderError as lpe:
            if lpe.is_quota_exhausted:
                logger.warning(
                    "RAG LLM quota exhausted. Preserving retrieved citations with user notice."
                )
                quota_notice = lpe.message or GEMINI_QUOTA_EXHAUSTED_MESSAGE
                answer_text = quota_notice
                token_usage = {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
            else:
                logger.error(f"RAG LLM execution failed: {lpe!s}")
                raise

        llm_latency = int((time.perf_counter() - llm_start) * 1000)

        # Record LLM latency metric
        from app.services.cache_service import cache_service

        await cache_service.record_latency("llm", float(llm_latency))

        # 6. Citation Generation (preserving already-retrieved sources if quota exhausted)
        if quota_notice is not None:
            citations = [
                {
                    "citation_index": item[3],
                    "chunk_id": str(item[0].id),
                    "document_id": str(item[1].id),
                    "document_title": item[1].original_filename,
                    "page_number": item[0].page_number,
                    "section_title": item[0].section_title,
                    "text": item[0].text,
                    "score": item[2],
                }
                for item in included_chunks
            ]
        else:
            citations = self._generate_citations(answer_text, included_chunks)
        total_latency = int((time.perf_counter() - start_time) * 1000)

        # 7. Persist metrics and query log to DB only when LLM completion succeeded (never count failed quota runs as served queries)
        if quota_notice is None:
            log_entry = RagQuery(
                user_id=user_id,
                query_text=question[:1020],
                answer_text=answer_text,
                provider=p_name.upper(),
                model_name=m_name,
                prompt_tokens=token_usage.get("prompt_tokens", 0),
                completion_tokens=token_usage.get("completion_tokens", 0),
                total_tokens=token_usage.get("total_tokens", 0),
                latency_ms=total_latency,
                confidence_score=confidence_score,
                citations=citations,
            )
            db.add(log_entry)
            await db.commit()

        # Format retrieved chunks schema output
        formatted_chunks = [
            {
                "chunk_id": str(c[0].id),
                "text": c[0].text,
                "page_number": c[0].page_number,
                "section_title": c[0].section_title,
                "document_id": str(c[1].id),
                "document_title": c[1].original_filename,
                "score": c[2],
            }
            for c in chunks
        ]

        return {
            "answer": answer_text,
            "citations": citations,
            "retrieved_chunks": formatted_chunks,
            "confidence_score": confidence_score,
            "latency": {
                "total_ms": total_latency,
                "retrieval_ms": retrieval_latency,
                "llm_ms": llm_latency,
            },
            "tokens_used": {
                "prompt_tokens": token_usage.get("prompt_tokens", 0),
                "completion_tokens": token_usage.get("completion_tokens", 0),
                "total_tokens": token_usage.get("total_tokens", 0),
            },
            "model_name": m_name,
            "provider": p_name.upper(),
        }

    async def get_rag_statistics(
        self, db: AsyncSession, user_id: uuid.UUID
    ) -> dict[str, Any]:
        """
        Compute analytic aggregates for user RAG executions.
        """
        # Count total
        count_stmt = select(func.count(RagQuery.id)).where(RagQuery.user_id == user_id)
        count_res = await db.execute(count_stmt)
        total_queries = count_res.scalar() or 0

        if total_queries == 0:
            return {
                "total_queries": 0,
                "average_latency_ms": 0.0,
                "total_tokens_used": 0,
                "provider_distribution": {"GEMINI": 0, "GROQ": 0},
            }

        # Average latency
        avg_stmt = select(func.avg(RagQuery.latency_ms)).where(
            RagQuery.user_id == user_id
        )
        avg_res = await db.execute(avg_stmt)
        avg_latency = float(avg_res.scalar() or 0.0)

        # Total tokens
        tokens_stmt = select(func.sum(RagQuery.total_tokens)).where(
            RagQuery.user_id == user_id
        )
        tokens_res = await db.execute(tokens_stmt)
        total_tokens = int(tokens_res.scalar() or 0)

        # Provider distribution
        provider_stmt = (
            select(RagQuery.provider, func.count(RagQuery.id))
            .where(RagQuery.user_id == user_id)
            .group_by(RagQuery.provider)
        )
        provider_res = await db.execute(provider_stmt)
        dist = {row[0]: row[1] for row in provider_res.all()}

        return {
            "total_queries": total_queries,
            "average_latency_ms": round(avg_latency, 2),
            "total_tokens_used": total_tokens,
            "provider_distribution": {
                "GEMINI": dist.get("GEMINI", 0),
                "GROQ": dist.get("GROQ", 0),
                **{k: v for k, v in dist.items() if k not in ("GEMINI", "GROQ")},
            },
        }
