"""
Enterprise RAG AI Assistant — Isolated PostgreSQL & pgvector Integration Tests
==============================================================================
Verifies real PostgreSQL + pgvector behavior (never SQLite fallback):
  - Async SQLAlchemy connection & Alembic head verification
  - pgvector extension availability
  - 768-dim vector insertion and similarity search via `<=>` cosine_distance
  - Retrieval ordering, threshold filtering, and JSON metadata filtering
  - Hybrid search (pgvector + keyword RRF) and tenant isolation
  - PostgreSQL transaction rollback and `pg_advisory_xact_lock` execution

Safety Guard:
  Reads ONLY `TEST_POSTGRES_URL` and strictly refuses non-local or Neon hosts.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncGenerator
from unittest.mock import patch
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.security import hash_password
from app.models.chunk import Chunk
from app.models.document import Document
from app.models.user import User
from app.models.user_memory import UserMemory
from app.schemas.user_memory import MemoryType, UserMemoryCreate
from app.services.memory_service import MemoryService
from app.services.retrieval_service import RetrievalService

_TEST_POSTGRES_URL = os.getenv("TEST_POSTGRES_URL", "").strip()

pytestmark = [
    pytest.mark.skipif(
        not _TEST_POSTGRES_URL,
        reason="TEST_POSTGRES_URL is not set; skipping isolated PostgreSQL pgvector tests.",
    ),
    pytest.mark.asyncio,
]


def _validate_isolated_postgres_url(url: str) -> str:
    parsed = urlparse(url)
    assert parsed.hostname in {
        "localhost",
        "127.0.0.1",
    }, f"Refusing non-local PostgreSQL host for tests: {parsed.hostname!r}"
    assert "neon.tech" not in url.lower(), "Refusing remote Neon DB URL in tests."
    return url


@pytest_asyncio.fixture()
async def pg_session() -> AsyncGenerator[AsyncSession, None]:
    """Provide an isolated AsyncSession connected strictly to TEST_POSTGRES_URL."""
    url = _validate_isolated_postgres_url(_TEST_POSTGRES_URL)
    pg_engine = create_async_engine(url, echo=False)
    session_factory = async_sessionmaker(
        bind=pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
        autocommit=False,
    )
    async with session_factory() as session:
        yield session
    await pg_engine.dispose()


def _unit_vec(primary_idx: int, value: float = 1.0) -> list[float]:
    vec = [0.0] * 768
    vec[primary_idx] = value
    return vec


class TestIsolatedPostgresPgvector:
    """Real PostgreSQL 16 + pgvector integration suite."""

    async def test_postgres_extension_and_alembic_head(
        self, pg_session: AsyncSession
    ) -> None:
        """Verify PostgreSQL dialect, pgvector extension, and Alembic head revision."""
        bind = pg_session.get_bind()
        assert bind.dialect.name == "postgresql"

        ext_res = await pg_session.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        )
        assert ext_res.scalar_one_or_none() == "vector"

        ver_res = await pg_session.execute(
            text("SELECT version_num FROM alembic_version")
        )
        assert ver_res.scalar_one() == "e7f8a9b0c1d2"

    async def test_pgvector_cosine_ordering_metadata_and_tenant_isolation(
        self, pg_session: AsyncSession
    ) -> None:
        """Verify `<=>` similarity ordering, JSON metadata filtering, hybrid search, and user isolation."""
        user_a_id = uuid.uuid4()
        user_b_id = uuid.uuid4()
        doc_a_id = uuid.uuid4()
        doc_b_id = uuid.uuid4()

        pw_hash = hash_password("TestPass123!")
        user_a = User(
            id=user_a_id,
            email=f"pga_{user_a_id.hex[:8]}@example.com",
            full_name="PG User A",
            hashed_password=pw_hash,
            is_active=True,
        )
        user_b = User(
            id=user_b_id,
            email=f"pgb_{user_b_id.hex[:8]}@example.com",
            full_name="PG User B",
            hashed_password=pw_hash,
            is_active=True,
        )
        doc_a = Document(
            id=doc_a_id,
            user_id=user_a_id,
            original_filename="pg_finance.pdf",
            stored_filename="pg_finance.pdf",
            mime_type="application/pdf",
            file_size=512,
            sha256_hash=f"sha_pga_{doc_a_id.hex}",
            storage_path=f"/tmp/pg_finance_{doc_a_id.hex}.pdf",
            processing_status="COMPLETED",
        )
        doc_b = Document(
            id=doc_b_id,
            user_id=user_b_id,
            original_filename="pg_secret_b.pdf",
            stored_filename="pg_secret_b.pdf",
            mime_type="application/pdf",
            file_size=512,
            sha256_hash=f"sha_pgb_{doc_b_id.hex}",
            storage_path=f"/tmp/pg_secret_{doc_b_id.hex}.pdf",
            processing_status="COMPLETED",
        )

        # Deterministic 768-dim orthogonal/opposite vectors for `<=>` verification:
        # query aligns strictly with axis 0 ([1.0, 0, ...]).
        chunk_best = Chunk(
            id=uuid.uuid4(),
            document_id=doc_a_id,
            chunk_index=0,
            text="Quarterly finance EBITDA grew 22 percent.",
            token_count=7,
            character_count=41,
            word_count=6,
            reading_time_estimate=1.0,
            language="en",
            chunk_metadata={"topic": "finance", "quarter": "Q3"},
            sha256_hash=f"sha_c1_{uuid.uuid4().hex}",
            embedding=_unit_vec(0, 1.0),
        )
        chunk_mid = Chunk(
            id=uuid.uuid4(),
            document_id=doc_a_id,
            chunk_index=1,
            text="Orthogonal engineering architecture notes.",
            token_count=5,
            character_count=42,
            word_count=4,
            reading_time_estimate=1.0,
            language="en",
            chunk_metadata={"topic": "engineering", "quarter": "Q3"},
            sha256_hash=f"sha_c2_{uuid.uuid4().hex}",
            embedding=_unit_vec(1, 1.0),
        )
        chunk_opp = Chunk(
            id=uuid.uuid4(),
            document_id=doc_a_id,
            chunk_index=2,
            text="Opposite polarity archive record.",
            token_count=5,
            character_count=33,
            word_count=4,
            reading_time_estimate=1.0,
            language="en",
            chunk_metadata={"topic": "archive", "quarter": "Q1"},
            sha256_hash=f"sha_c3_{uuid.uuid4().hex}",
            embedding=_unit_vec(0, -1.0),
        )
        chunk_other_tenant = Chunk(
            id=uuid.uuid4(),
            document_id=doc_b_id,
            chunk_index=0,
            text="Tenant B exact vector secret data.",
            token_count=6,
            character_count=34,
            word_count=6,
            reading_time_estimate=1.0,
            language="en",
            chunk_metadata={"topic": "finance"},
            sha256_hash=f"sha_cb_{uuid.uuid4().hex}",
            embedding=_unit_vec(0, 1.0),
        )

        pg_session.add_all(
            [
                user_a,
                user_b,
                doc_a,
                doc_b,
                chunk_best,
                chunk_mid,
                chunk_opp,
                chunk_other_tenant,
            ]
        )
        await pg_session.commit()

        retrieval = RetrievalService()
        query_vec = _unit_vec(0, 1.0)

        try:
            with patch.object(
                retrieval.embedding_service, "embed_batch", return_value=[query_vec]
            ):
                # 1. Real pgvector `<=>` semantic ordering (normalized score in [0, 1])
                sem_results = await retrieval.search_semantic(
                    db=pg_session,
                    query_text="Quarterly finance EBITDA",
                    user_id=user_a_id,
                    top_k=5,
                    threshold=0.0,
                    normalize_scores=True,
                )
                assert [r[0].id for r in sem_results] == [
                    chunk_best.id,
                    chunk_mid.id,
                    chunk_opp.id,
                ]
                assert sem_results[0][2] == pytest.approx(1.0, abs=1e-4)
                assert sem_results[1][2] == pytest.approx(0.5, abs=1e-4)
                assert sem_results[2][2] == pytest.approx(0.0, abs=1e-4)

                # 2. JSON metadata filter on PostgreSQL
                meta_results = await retrieval.search_semantic(
                    db=pg_session,
                    query_text="Quarterly finance EBITDA",
                    user_id=user_a_id,
                    top_k=5,
                    threshold=0.0,
                    filters={"metadata": {"topic": "finance"}},
                )
                assert len(meta_results) == 1
                assert meta_results[0][0].id == chunk_best.id

                # 3. Hybrid search RRF on PostgreSQL
                hybrid_results = await retrieval.search_hybrid(
                    db=pg_session,
                    query_text="EBITDA finance",
                    user_id=user_a_id,
                    top_k=3,
                    threshold=0.0,
                )
                assert len(hybrid_results) >= 1
                assert hybrid_results[0][0].id == chunk_best.id

                # 4. Strict tenant isolation
                user_b_results = await retrieval.search_semantic(
                    db=pg_session,
                    query_text="Quarterly finance EBITDA",
                    user_id=user_b_id,
                    top_k=5,
                    threshold=0.0,
                )
                assert all(r[0].document_id == doc_b_id for r in user_b_results)
                assert all(r[0].id != chunk_best.id for r in user_b_results)
        finally:
            await pg_session.execute(
                delete(Chunk).where(Chunk.document_id.in_([doc_a_id, doc_b_id]))
            )
            await pg_session.execute(
                delete(Document).where(Document.id.in_([doc_a_id, doc_b_id]))
            )
            await pg_session.execute(
                delete(User).where(User.id.in_([user_a_id, user_b_id]))
            )
            await pg_session.commit()

    async def test_postgres_transaction_rollback_and_advisory_lock(
        self, pg_session: AsyncSession
    ) -> None:
        """Verify PostgreSQL rollback isolation and MemoryService pg_advisory_xact_lock execution."""
        user_id = uuid.uuid4()
        user = User(
            id=user_id,
            email=f"pglock_{user_id.hex[:8]}@example.com",
            full_name="PG Lock User",
            hashed_password=hash_password("LockPass123!"),
            is_active=True,
        )
        pg_session.add(user)
        await pg_session.commit()

        rollback_doc_id = uuid.uuid4()
        try:
            # 1. Verify uncommitted transaction rollback does not persist rows
            pg_session.add(
                Document(
                    id=rollback_doc_id,
                    user_id=user_id,
                    original_filename="rolled_back.txt",
                    stored_filename="rolled_back.txt",
                    mime_type="text/plain",
                    file_size=10,
                    sha256_hash=f"sha_rb_{rollback_doc_id.hex}",
                    storage_path=f"/tmp/rb_{rollback_doc_id.hex}.txt",
                    processing_status="UPLOADED",
                )
            )
            await pg_session.rollback()

            check_rb = await pg_session.execute(
                select(Document).where(Document.id == rollback_doc_id)
            )
            assert check_rb.scalar_one_or_none() is None

            # 2. Verify MemoryService exercises pg_advisory_xact_lock cleanly on PostgreSQL
            created_mem = await MemoryService.create_memory(
                db=pg_session,
                user_id=user_id,
                data=UserMemoryCreate(
                    content="Prefer PostgreSQL pgvector HNSW cosine retrieval.",
                    memory_type=MemoryType.PREFERENCE,
                ),
            )
            assert created_mem.id is not None
            assert created_mem.user_id == user_id
        finally:
            await pg_session.execute(
                delete(UserMemory).where(UserMemory.user_id == user_id)
            )
            await pg_session.execute(delete(User).where(User.id == user_id))
            await pg_session.commit()
