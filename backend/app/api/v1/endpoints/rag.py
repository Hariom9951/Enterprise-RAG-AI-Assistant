"""
Enterprise RAG AI Assistant — RAG API Endpoints Router
======================================================
Exposes user RAG search queries, scoped searches, model choices, and stats.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import settings
from app.db.session import get_db
from app.dependencies import get_current_active_user
from app.models.user import User
from app.schemas.rag import (
    LLMProviderStatusItem,
    RAGModelItem,
    RAGQueryRequest,
    RAGQueryResponse,
    RAGStatisticsResponse,
)
from app.schemas.search import SearchFilters
from app.services import document_service
from app.services.llm_providers import (
    LLMProviderError,
    get_groq_models_catalog,
    get_provider_catalog,
)
from app.services.rag_service import RAGService

router = APIRouter()
rag_service = RAGService()


@router.post(
    "/query",
    response_model=RAGQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute global RAG query.",
    description="Query knowledge chunks across all owned documents to generate a grounded answer with citations.",
)
async def global_rag_query(
    payload: RAGQueryRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> RAGQueryResponse:
    try:
        results = await rag_service.execute_rag(
            db=db,
            question=payload.question,
            user_id=current_user.id,
            top_k=payload.top_k,
            threshold=payload.threshold,
            filters=payload.filters.model_dump() if payload.filters else None,
            use_reranker=payload.use_reranker,
            provider_name=payload.provider,
            model_name=payload.model,
        )
        return RAGQueryResponse.model_validate(results)
    except LLMProviderError as lpe:
        raise HTTPException(
            status_code=lpe.status_code or status.HTTP_502_BAD_GATEWAY,
            detail=lpe.message,
        ) from lpe
    except Exception as e:
        logger_msg = f"RAG Query Failed: {e!s}"
        from app.core.logging import logger

        logger.error(logger_msg)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate RAG answer. Please try again later.",
        ) from e


@router.post(
    "/query/document/{document_id}",
    response_model=RAGQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute document-scoped RAG query.",
    description="Restricts the retrieval context search to a single document ID owned by the user.",
)
async def document_scoped_rag_query(
    document_id: uuid.UUID,
    payload: RAGQueryRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> RAGQueryResponse:
    # 1. Verify ownership/existence first
    await document_service.get_document_by_id(db, document_id, current_user.id)

    # 2. Coerce filters
    search_filters = payload.filters or SearchFilters()
    search_filters.document_ids = [document_id]

    try:
        results = await rag_service.execute_rag(
            db=db,
            question=payload.question,
            user_id=current_user.id,
            top_k=payload.top_k,
            threshold=payload.threshold,
            filters=search_filters.model_dump(),
            use_reranker=payload.use_reranker,
            provider_name=payload.provider,
            model_name=payload.model,
        )
        return RAGQueryResponse.model_validate(results)
    except LLMProviderError as lpe:
        raise HTTPException(
            status_code=lpe.status_code or status.HTTP_502_BAD_GATEWAY,
            detail=lpe.message,
        ) from lpe
    except Exception as e:
        logger_msg = f"Document-Scoped RAG Query Failed: {e!s}"
        from app.core.logging import logger

        logger.error(logger_msg)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate document RAG answer. Please try again later.",
        ) from e


@router.get(
    "/models",
    response_model=list[RAGModelItem],
    status_code=status.HTTP_200_OK,
    summary="List available LLM models.",
    description="Returns metadata of all active configured LLM provider options.",
)
async def list_models(
    current_user: User = Depends(get_current_active_user),
) -> list[RAGModelItem]:
    default_prov = (settings.llm_provider or "gemini").strip().lower()
    items = [
        RAGModelItem(
            provider="GEMINI",
            model_name=settings.gemini_model,
            is_default=(default_prov == "gemini"),
        )
    ]
    if settings.is_groq_configured():
        for groq_spec in get_groq_models_catalog():
            m_name = str(groq_spec["model_name"])
            items.append(
                RAGModelItem(
                    provider="GROQ",
                    model_name=m_name,
                    is_default=(
                        default_prov == "groq" and m_name == settings.groq_model
                    ),
                )
            )
    return items


@router.get(
    "/providers",
    response_model=list[LLMProviderStatusItem],
    status_code=status.HTTP_200_OK,
    summary="List LLM providers and configuration status.",
    description="Returns safe readiness status and supported models for Gemini and Groq without secrets.",
)
async def list_providers(
    current_user: User = Depends(get_current_active_user),
) -> list[LLMProviderStatusItem]:
    return [LLMProviderStatusItem.model_validate(p) for p in get_provider_catalog()]


@router.get(
    "/statistics",
    response_model=RAGStatisticsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get RAG execution statistics.",
    description="Retrieve cumulative statistics and token accounting aggregates for active user.",
)
async def get_rag_statistics(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> RAGStatisticsResponse:
    stats = await rag_service.get_rag_statistics(db, current_user.id)
    return RAGStatisticsResponse.model_validate(stats)
