"""
Enterprise RAG AI Assistant — Database & Redis URL Compatibility Helpers
========================================================================
Normalizes cloud provider URLs (Neon PostgreSQL + Upstash Redis TLS)
for SQLAlchemy asyncpg engines, Alembic migrations, and Celery brokers.
"""

from __future__ import annotations

import ssl
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse


def prepare_async_engine_url_and_connect_args(
    raw_url: str,
) -> tuple[str, dict[str, Any]]:
    """
    Normalize a PostgreSQL/SQLite URL for SQLAlchemy `create_async_engine`.

    Handles Neon/libpq URL parameters (`sslmode`, `channel_binding`) that
    `asyncpg.connect()` rejects as unexpected keyword arguments, translating
    them into `connect_args["ssl"]`.
    """
    cleaned = raw_url.strip()
    if cleaned.startswith("postgres://"):
        cleaned = "postgresql+asyncpg://" + cleaned[len("postgres://") :]
    elif cleaned.startswith("postgresql://"):
        cleaned = "postgresql+asyncpg://" + cleaned[len("postgresql://") :]

    if "postgresql+asyncpg" not in cleaned:
        return cleaned, {}

    parsed = urlparse(cleaned)
    params = dict(parse_qsl(parsed.query, keep_blank_values=True))

    sslmode = params.pop("sslmode", "").strip().lower()
    params.pop("channel_binding", None)

    connect_args: dict[str, Any] = {}
    if sslmode in ("verify-ca", "verify-full"):
        connect_args["ssl"] = ssl.create_default_context()
    elif sslmode in ("require", "prefer", "allow"):
        connect_args["ssl"] = "require"

    rebuilt = urlunparse(parsed._replace(query=urlencode(params)))
    return rebuilt, connect_args


def prepare_celery_redis_url(raw_url: str) -> str:
    """
    Ensure `rediss://` TLS URLs (such as Upstash Redis) include
    `ssl_cert_reqs=CERT_REQUIRED` required by Celery/Kombu Redis transport.
    """
    cleaned = raw_url.strip()
    if not cleaned.startswith("rediss://"):
        return cleaned

    parsed = urlparse(cleaned)
    params = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if "ssl_cert_reqs" not in params:
        params["ssl_cert_reqs"] = "CERT_REQUIRED"
    return urlunparse(parsed._replace(query=urlencode(params)))
