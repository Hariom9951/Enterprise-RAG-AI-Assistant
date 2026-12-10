"""
Enterprise RAG AI Assistant — Multi-Provider Vector Embedding Service
=======================================================================
Supports three independently configurable embedding providers sharing a unified
async interface:
  1. `pytorch` (alias `local`): SentenceTransformers + PyTorch BGE inference
     (enterprise profile default).
  2. `onnx`: Lightweight quantized ONNX Runtime inference via `fastembed`
     (optional local/server deployment without PyTorch).
  3. `gemini`: Asynchronous REST API calls to Gemini Embeddings (`gemini-embedding-001`
     or `gemini-embedding-2`) with Matryoshka 768-dim output (cloud profile default).

All heavy libraries (`sentence_transformers`, `fastembed`) are lazily imported
only when their respective provider is actively invoked.
"""

from __future__ import annotations

import asyncio
import datetime
import math
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import httpx
from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

if TYPE_CHECKING:
    from fastembed import TextEmbedding
    from sentence_transformers import SentenceTransformer

from app.config.settings import settings
from app.models.chunk import Chunk
from app.models.document import Document

DEFAULT_BGE_MODEL = "BAAI/bge-base-en-v1.5"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"


class EmbeddingConfigurationError(RuntimeError):
    """Raised when an embedding provider is misconfigured or missing dependencies."""


class EmbeddingProviderExecutionError(RuntimeError):
    """Raised when upstream or runtime embedding generation fails."""


def _is_retryable_status(status_code: int) -> bool:
    return status_code in (429, 500, 502, 503, 504)


class EmbeddingService:
    """
    Unified multi-provider embedding service supporting PyTorch, ONNX, and Gemini.
    """

    _model: SentenceTransformer | None = None
    _onnx_model: TextEmbedding | None = None
    _pytorch_lock = asyncio.Lock()
    _onnx_lock = asyncio.Lock()
    _onnx_infer_semaphore = asyncio.Semaphore(1)

    def __init__(self) -> None:
        pass

    @classmethod
    def resolve_effective_provider(cls) -> str:
        """Return canonical active embedding provider ('pytorch', 'onnx', or 'gemini')."""
        return settings.normalized_embedding_provider

    @classmethod
    def resolve_effective_model_name(cls) -> str:
        """Return the active embedding model name for the configured provider."""
        provider = cls.resolve_effective_provider()
        if provider == "gemini" and settings.embedding_model == DEFAULT_BGE_MODEL:
            return DEFAULT_GEMINI_EMBEDDING_MODEL
        return settings.embedding_model

    @classmethod
    def get_active_descriptor(cls) -> dict[str, Any]:
        """Return active embedding provider metadata for observability and compatibility checks."""
        return {
            "provider": cls.resolve_effective_provider(),
            "model": cls.resolve_effective_model_name(),
            "dimension": settings.vector_dimension,
        }

    @classmethod
    async def get_model(cls) -> SentenceTransformer:
        """
        Lazily load and cache the SentenceTransformers (PyTorch) model on first call.
        Never imports `sentence_transformers` or `torch` when running `gemini` or `onnx`.
        """
        if cls._onnx_model is not None:
            raise EmbeddingConfigurationError(
                "Cannot initialize PyTorch model while ONNX embedding model is loaded in-process."
            )

        if cls._model is None:
            async with cls._pytorch_lock:
                if cls._model is None:
                    try:
                        from sentence_transformers import (
                            SentenceTransformer,  # noqa: PLC0415
                        )
                    except ImportError as exc:
                        raise EmbeddingConfigurationError(
                            "PyTorch / sentence-transformers is not installed in this environment. "
                            "Use EMBEDDING_PROVIDER=gemini in cloud mode or install backend/requirements.txt."
                        ) from exc

                    model_name = settings.embedding_model
                    device = settings.embedding_device
                    logger.info(
                        f"[Embedding:PyTorch] Lazy-loading '{model_name}' on device '{device}'..."
                    )
                    start_time = time.perf_counter()
                    cls._model = await asyncio.to_thread(
                        SentenceTransformer, model_name, device=device
                    )
                    duration = time.perf_counter() - start_time
                    logger.info(
                        f"[Embedding:PyTorch] Model loaded successfully in {duration:.3f}s."
                    )
        assert cls._model is not None
        return cls._model

    @classmethod
    async def get_onnx_model(cls) -> TextEmbedding:
        """
        Lazily load and cache a quantized ONNX embedding model via FastEmbed (CPU only).
        Enforces single-thread execution by default and avoids PyTorch dependencies.
        """
        if cls._model is not None:
            raise EmbeddingConfigurationError(
                "Cannot initialize ONNX model while PyTorch embedding model is loaded in-process."
            )

        if cls._onnx_model is None:
            async with cls._onnx_lock:
                if cls._onnx_model is None:
                    try:
                        from fastembed import TextEmbedding  # noqa: PLC0415
                    except ImportError as exc:
                        raise EmbeddingConfigurationError(
                            "fastembed is not installed in this environment. "
                            "Install backend/requirements-onnx.txt to use EMBEDDING_PROVIDER=onnx."
                        ) from exc

                    model_name = cls.resolve_effective_model_name()
                    threads = settings.embedding_onnx_threads
                    logger.info(
                        f"[Embedding:ONNX] Lazy-loading '{model_name}' (threads={threads}, cpu)..."
                    )
                    start_time = time.perf_counter()

                    def _init_onnx() -> TextEmbedding:
                        return TextEmbedding(
                            model_name=model_name,
                            threads=threads,
                            providers=["CPUExecutionProvider"],
                        )

                    cls._onnx_model = await asyncio.to_thread(_init_onnx)
                    duration = time.perf_counter() - start_time
                    logger.info(
                        f"[Embedding:ONNX] Model loaded successfully in {duration:.3f}s."
                    )
        assert cls._onnx_model is not None
        return cls._onnx_model

    @staticmethod
    def _l2_normalize(vector: list[float]) -> list[float]:
        """L2-normalize embedding vectors (recommended for MRL <3072 dims)."""
        norm = math.sqrt(sum(v * v for v in vector))
        if norm <= 0.0:
            return vector
        return [v / norm for v in vector]

    @staticmethod
    def _validate_vector_dimension(vector: list[float], provider: str) -> None:
        if len(vector) != settings.vector_dimension:
            raise EmbeddingProviderExecutionError(
                f"Embedding provider '{provider}' returned dimension {len(vector)}, "
                f"expected VECTOR_DIMENSION={settings.vector_dimension}."
            )

    @staticmethod
    def _truncate_texts_for_local_model(texts: list[str]) -> list[str]:
        """Bound input sequence character lengths safely for CPU inference."""
        max_chars = max(settings.embedding_max_length * 6, 256)
        return [text[:max_chars] if len(text) > max_chars else text for text in texts]

    async def _embed_batch_onnx(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized CPU embeddings using FastEmbed ONNX Runtime."""
        model = await self.get_onnx_model()
        bounded_texts = self._truncate_texts_for_local_model(texts)

        async with self._onnx_infer_semaphore:

            def _encode_onnx() -> list[list[float]]:
                raw_vecs = list(
                    model.embed(
                        bounded_texts,
                        batch_size=min(settings.embedding_batch_size, 8),
                    )
                )
                return [
                    self._l2_normalize([float(x) for x in vec.tolist()])
                    for vec in raw_vecs
                ]

            vectors = await asyncio.to_thread(_encode_onnx)

        for vec in vectors:
            self._validate_vector_dimension(vec, "onnx")
        return vectors

    @staticmethod
    async def _post_gemini_embed_slice(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        max_attempts: int = 3,
    ) -> httpx.Response:
        """Execute a Gemini batchEmbedContents POST with bounded retries on transient errors."""
        resp: httpx.Response | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    resp = await client.post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                if attempt < max_attempts:
                    await asyncio.sleep(float(2 ** (attempt - 1)))
                    continue
                raise EmbeddingProviderExecutionError(
                    f"Gemini embedding request failed due to network error: {exc!s}"
                ) from exc

            if resp.status_code == 200:
                return resp
            if _is_retryable_status(resp.status_code) and attempt < max_attempts:
                retry_after_raw = resp.headers.get("retry-after") or resp.headers.get(
                    "Retry-After"
                )
                delay = float(2 ** (attempt - 1))
                if retry_after_raw:
                    try:
                        delay = min(float(retry_after_raw.strip()), 10.0)
                    except ValueError:
                        pass
                logger.warning(
                    f"[Embedding:Gemini] Transient HTTP {resp.status_code} on attempt "
                    f"{attempt}/{max_attempts}; retrying in {delay:.1f}s..."
                )
                await asyncio.sleep(delay)
                continue
            return resp
        assert resp is not None
        return resp

    async def _embed_batch_gemini(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings using Gemini REST `batchEmbedContents` with bounded retries,
        explicit rate-limit/auth/model error classification, and L2 normalization.
        """
        api_key = (settings.gemini_api_key or "").strip()
        if not api_key:
            raise EmbeddingConfigurationError(
                "GEMINI_API_KEY must be configured when EMBEDDING_PROVIDER='gemini'."
            )

        model_name = self.resolve_effective_model_name()
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:batchEmbedContents"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }

        all_vectors: list[list[float]] = []

        # Gemini batchEmbedContents accepts up to 100 requests per call
        for start in range(0, len(texts), 100):
            slice_texts = texts[start : start + 100]
            payload = {
                "requests": [
                    {
                        "model": f"models/{model_name}",
                        "content": {"parts": [{"text": text}]},
                        "outputDimensionality": settings.vector_dimension,
                    }
                    for text in slice_texts
                ]
            }

            resp = await self._post_gemini_embed_slice(url, payload, headers)

            if resp.status_code in (401, 403):
                raise EmbeddingConfigurationError(
                    f"Gemini embedding authentication failed (HTTP {resp.status_code}). "
                    "Please verify GEMINI_API_KEY."
                )
            if resp.status_code == 404:
                raise EmbeddingConfigurationError(
                    f"Gemini embedding model '{model_name}' was not found (HTTP 404)."
                )
            if resp.status_code == 429:
                raise EmbeddingProviderExecutionError(
                    "Gemini embedding rate limit or quota exceeded (HTTP 429)."
                )
            if resp.status_code != 200:
                raise EmbeddingProviderExecutionError(
                    f"Gemini embedding API failed with HTTP {resp.status_code}."
                )

            data = resp.json()
            embeddings_list = data.get("embeddings", [])
            if len(embeddings_list) != len(slice_texts):
                raise EmbeddingProviderExecutionError(
                    "Gemini embedding API returned an unexpected number of vectors."
                )
            for item in embeddings_list:
                values = self._l2_normalize([float(v) for v in item.get("values", [])])
                self._validate_vector_dimension(values, "gemini")
                all_vectors.append(values)

        return all_vectors

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Asynchronously generate embeddings for a batch of texts using the active provider:
        `pytorch`, `onnx`, or `gemini`.
        """
        if not texts:
            return []

        provider = self.resolve_effective_provider()
        start_time = time.perf_counter()

        if provider == "gemini":
            vectors = await self._embed_batch_gemini(texts)
        elif provider == "onnx":
            vectors = await self._embed_batch_onnx(texts)
        else:
            model = await self.get_model()
            embeddings = await asyncio.to_thread(
                model.encode,
                texts,
                batch_size=settings.embedding_batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            vectors = [emb.tolist() for emb in embeddings]
            for vec in vectors:
                self._validate_vector_dimension(vec, "pytorch")

        duration_ms = (time.perf_counter() - start_time) * 1000

        from app.services.cache_service import cache_service

        await cache_service.record_latency("embedding", duration_ms)
        return vectors

    async def embed_document_chunks(
        self,
        db: AsyncSession,
        document_id: uuid.UUID,
        progress_callback: Callable[[int, int], Any] | None = None,
    ) -> None:
        """
        Fetch all chunks of a document, generate embeddings in batches,
        and update the database idempotently with provider/model metadata.
        """
        query = (
            select(Chunk)
            .where(Chunk.document_id == document_id)
            .order_by(Chunk.chunk_index.asc())
        )
        result = await db.execute(query)
        chunks = list(result.scalars().all())

        if not chunks:
            logger.warning(
                f"No chunks found for document {document_id}. Skipping embedding."
            )
            return

        total_chunks = len(chunks)
        provider = self.resolve_effective_provider()
        model_name = self.resolve_effective_model_name()
        version = f"{provider}:1.0.0"

        logger.info(
            f"Generating embeddings for document {document_id} ({total_chunks} chunks) "
            f"via provider='{provider}', model='{model_name}'..."
        )

        batch_size = settings.embedding_batch_size
        for i in range(0, total_chunks, batch_size):
            batch_chunks = chunks[i : i + batch_size]
            batch_texts = [c.text for c in batch_chunks]

            start_time = time.perf_counter()
            embeddings = await self.embed_batch(batch_texts)
            duration_ms = int((time.perf_counter() - start_time) * 1000)

            for idx, chunk in enumerate(batch_chunks):
                chunk.embedding = embeddings[idx]
                chunk.embedding_model = model_name
                chunk.embedding_version = version
                chunk.embedded_at = datetime.datetime.now(datetime.UTC)
                chunk.embedding_duration_ms = int(duration_ms / len(batch_chunks))

            await db.commit()

            processed = min(i + batch_size, total_chunks)
            if progress_callback:
                try:
                    if asyncio.iscoroutinefunction(progress_callback):
                        await progress_callback(processed, total_chunks)
                    else:
                        progress_callback(processed, total_chunks)
                except Exception as e:
                    logger.warning(
                        f"Failed to execute embedding progress callback: {e}"
                    )

        logger.info(
            f"Finished generating embeddings for document {document_id} successfully."
        )


async def get_embedding_compatibility_summary(
    db: AsyncSession,
    user_id: uuid.UUID,
) -> dict[str, Any]:
    """
    Inspect user's indexed chunks and report whether any were created with an
    incompatible embedding model/space relative to the active configuration.
    """
    descriptor = EmbeddingService.get_active_descriptor()
    active_model = descriptor["model"]

    stmt = (
        select(Chunk.embedding_model, func.count(Chunk.id))
        .join(Document, Chunk.document_id == Document.id)
        .where(Document.user_id == user_id, Chunk.embedding.is_not(None))
        .group_by(Chunk.embedding_model)
    )
    rows = (await db.execute(stmt)).all()

    compatible_chunks = 0
    incompatible_chunks = 0
    models_present: dict[str, int] = {}

    for model_label, count in rows:
        label = model_label or "unspecified"
        models_present[label] = int(count)
        if model_label == active_model:
            compatible_chunks += int(count)
        else:
            incompatible_chunks += int(count)

    return {
        "active_provider": descriptor["provider"],
        "active_model": active_model,
        "vector_dimension": descriptor["dimension"],
        "compatible_chunks": compatible_chunks,
        "incompatible_chunks": incompatible_chunks,
        "requires_reindex": incompatible_chunks > 0,
        "indexed_models": models_present,
    }
