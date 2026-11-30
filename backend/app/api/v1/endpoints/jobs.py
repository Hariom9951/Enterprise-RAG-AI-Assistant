"""
Enterprise RAG AI Assistant — Celery Background Jobs API Router
=============================================================
Defines tenant-isolated endpoint for polling background task state.
"""

from __future__ import annotations

import uuid
from typing import Any

from celery.result import AsyncResult
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.dependencies import get_current_active_user
from app.models.user import User
from app.services import document_service
from app.services.cache_service import cache_service
from app.tasks.celery_app import celery_app

router = APIRouter()


@router.get(
    "/{job_id}",
    summary="Get background task execution details.",
    description="Poll task execution status and metadata for a job owned by the authenticated user.",
)
async def get_job_status(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
) -> dict[str, Any]:
    """Retrieve state and payload metrics from Celery's result backend with strict tenant verification."""
    cleaned_job_id = job_id.strip()
    if not cleaned_job_id or len(cleaned_job_id) > 128:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or access denied.",
        )

    res = AsyncResult(cleaned_job_id, app=celery_app)
    owner_id = await cache_service.get(f"job:owner:{cleaned_job_id}")

    authorized = False
    if isinstance(owner_id, str) and owner_id:
        authorized = owner_id == str(current_user.id)
    elif res.state == "SUCCESS" and isinstance(res.result, dict):
        raw_doc_id = res.result.get("doc_id")
        if raw_doc_id:
            try:
                await document_service.get_document_by_id(
                    db=db,
                    doc_id=uuid.UUID(str(raw_doc_id)),
                    user_id=current_user.id,
                )
                authorized = True
            except Exception:
                authorized = False

    if not authorized:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or access denied.",
        )

    result_data: Any = None
    error_data: str | None = None

    if res.state == "SUCCESS":
        result_data = res.result
    elif res.state == "FAILURE":
        error_data = "Background document processing task failed."

    return {
        "job_id": cleaned_job_id,
        "state": res.state,
        "completed": res.ready(),
        "result": result_data,
        "error": error_data,
    }
