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
import os
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from app.config.settings import get_settings
from app.db.session import dispose_engine, verify_database_connection


def _import_alembic() -> tuple[Any, Any]:
    """Import Alembic's ``command`` and ``Config`` without shadowing by local ``./alembic``."""
    saved_path = list(sys.path)
    cwd_norm = os.path.abspath(os.getcwd()).lower()
    app_root = str(Path(__file__).resolve().parents[2]).lower()
    sys.path = [
        p
        for p in saved_path
        if p and os.path.abspath(p).lower() not in (cwd_norm, app_root)
    ]
    existing = sys.modules.get("alembic")
    if existing is not None and not hasattr(existing, "command"):
        sys.modules.pop("alembic", None)
    try:
        from alembic import command
        from alembic.config import Config

        return command, Config
    finally:
        sys.path = saved_path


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
    command, Config = _import_alembic()
    ini_path = Path(__file__).resolve().parents[2] / "alembic.ini"
    alembic_cfg = Config(str(ini_path))
    alembic_cfg.set_main_option("script_location", str(ini_path.parent / "alembic"))
    command.upgrade(alembic_cfg, "head")
    logger.info("[Startup] Alembic migrations completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
