"""
Enterprise RAG AI Assistant — Pre-Start Verification & Migration Runner
=======================================================================
Safe startup entrypoint for cloud deployments (e.g. Render Docker container):
  1. Validates Settings / environment configuration (fails fast on misconfig).
  2. Checks database connectivity with bounded exponential-backoff retries
     (handles Neon scale-to-zero cold wakes cleanly).
  3. Executes `alembic upgrade head` and fails fast if migrations fail.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys

from loguru import logger

from app.config.settings import get_settings
from app.db.session import dispose_engine, verify_database_connection


async def _verify_db_with_retries(
    max_attempts: int = 5, base_delay: float = 2.0
) -> None:
    """Verify PostgreSQL connectivity using bounded retries for transient cold starts."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            await verify_database_connection()
            return
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts:
                break
            delay = min(base_delay * (2 ** (attempt - 1)), 15.0)
            logger.warning(
                f"[Startup] Database check attempt {attempt}/{max_attempts} failed ({exc}); "
                f"retrying in {delay:.1f}s..."
            )
            await asyncio.sleep(delay)
    await dispose_engine()
    raise RuntimeError(
        f"Database connectivity check failed after {max_attempts} attempts: {last_exc}"
    )


def main() -> int:
    cfg = get_settings()
    logger.info(
        f"[Startup] Profile={cfg.deployment_profile} | Env={cfg.environment} | "
        f"EmbeddingProvider={cfg.normalized_embedding_provider} | "
        f"BackgroundMode={'celery' if cfg.use_celery_worker else 'fastapi_background_tasks'}"
    )

    asyncio.run(_verify_db_with_retries())
    # Dispose async engine cleanly before invoking Alembic in a fresh subprocess
    asyncio.run(dispose_engine())

    logger.info("[Startup] Applying Alembic migrations (alembic upgrade head)...")
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], check=True)
    logger.info("[Startup] Alembic migrations completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
