"""
Enterprise RAG AI Assistant — Document Binary Storage Service
=============================================================
Provides a minimal storage abstraction supporting:
  - Local filesystem (`storage_backend="local"`, default for local dev)
  - Cloudflare R2 S3-compatible object storage (`storage_backend="r2"`)

Uses pure Python AWS SigV4 signing + ``httpx`` so no extra SDK dependencies
(such as boto3/botocore) are required on memory-constrained deployments.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, urlparse

import httpx
from loguru import logger

from app.config.settings import settings

R2_SCHEME_PREFIX = "r2://"


def is_r2_storage_path(storage_path: str | None) -> bool:
    """Return True when a document storage_path points to Cloudflare R2."""
    return bool(storage_path and storage_path.startswith(R2_SCHEME_PREFIX))


def _r2_key_from_path(storage_path: str) -> str:
    return storage_path[len(R2_SCHEME_PREFIX) :].lstrip("/")


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sigv4_headers(
    method: str,
    url: str,
    access_key_id: str,
    secret_access_key: str,
    payload: bytes = b"",
    content_type: str | None = None,
    region: str = "auto",
) -> dict[str, str]:
    """Generate AWS Signature Version 4 headers for Cloudflare R2 S3 API calls."""
    parsed = urlparse(url)
    host = parsed.netloc
    canonical_uri = quote(parsed.path or "/", safe="/-_.~")
    now = datetime.now(UTC)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    payload_hash = hashlib.sha256(payload).hexdigest()

    headers_to_sign: dict[str, str] = {
        "host": host,
        "x-amz-content-sha256": payload_hash,
        "x-amz-date": amz_date,
    }
    if content_type:
        headers_to_sign["content-type"] = content_type

    sorted_keys = sorted(headers_to_sign.keys())
    canonical_headers = "".join(f"{k}:{headers_to_sign[k]}\n" for k in sorted_keys)
    signed_headers = ";".join(sorted_keys)

    canonical_request = "\n".join(
        [
            method.upper(),
            canonical_uri,
            parsed.query,
            canonical_headers,
            signed_headers,
            payload_hash,
        ]
    )
    credential_scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )

    k_date = _hmac_sha256(("AWS4" + secret_access_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, "s3")
    k_signing = _hmac_sha256(k_service, "aws4_request")
    signature = hmac.new(
        k_signing, string_to_sign.encode("utf-8"), hashlib.sha256
    ).hexdigest()

    authorization = (
        f"AWS4-HMAC-SHA256 Credential={access_key_id}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    out = {
        "x-amz-date": amz_date,
        "x-amz-content-sha256": payload_hash,
        "Authorization": authorization,
    }
    if content_type:
        out["Content-Type"] = content_type
    return out


class StorageServiceError(RuntimeError):
    """Raised when persistent object storage operations fail."""


class R2StorageClient:
    """Async Cloudflare R2 object storage client using SigV4-signed HTTP requests."""

    def _resolve_config(self) -> tuple[str, str, str, str]:
        endpoint = (settings.r2_endpoint_url or "").strip().rstrip("/")
        if not endpoint:
            account_id = (settings.r2_account_id or "").strip()
            if not account_id:
                raise StorageServiceError(
                    "R2 endpoint is not configured (set R2_ACCOUNT_ID or R2_ENDPOINT_URL)."
                )
            endpoint = f"https://{account_id}.r2.cloudflarestorage.com"

        bucket = (settings.r2_bucket_name or "").strip()
        access_key = (settings.r2_access_key_id or "").strip()
        secret = (
            settings.r2_secret_access_key.get_secret_value().strip()
            if settings.r2_secret_access_key
            else ""
        )
        if not (bucket and access_key and secret):
            raise StorageServiceError("Cloudflare R2 credentials are incomplete.")
        return endpoint, bucket, access_key, secret

    def _object_url(self, key: str) -> tuple[str, str, str]:
        endpoint, bucket, access_key, secret = self._resolve_config()
        clean_key = key.lstrip("/")
        return f"{endpoint}/{bucket}/{clean_key}", access_key, secret

    async def put_file(
        self, local_path: str | Path, object_key: str, content_type: str
    ) -> str:
        """Upload a local file to Cloudflare R2 and return its ``r2://`` URI."""
        url, access_key, secret = self._object_url(object_key)
        payload = Path(local_path).read_bytes()
        headers = _sigv4_headers(
            method="PUT",
            url=url,
            access_key_id=access_key,
            secret_access_key=secret,
            payload=payload,
            content_type=content_type,
        )
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.put(url, content=payload, headers=headers)
        if resp.status_code not in (200, 201, 204):
            raise StorageServiceError(
                f"Cloudflare R2 upload failed with HTTP {resp.status_code}."
            )
        return f"{R2_SCHEME_PREFIX}{object_key.lstrip('/')}"

    async def download_to_temp(self, storage_path: str, suffix: str = "") -> Path:
        """Download an ``r2://`` object into a temporary local file for text extraction."""
        key = _r2_key_from_path(storage_path)
        url, access_key, secret = self._object_url(key)
        headers = _sigv4_headers(
            method="GET",
            url=url,
            access_key_id=access_key,
            secret_access_key=secret,
        )
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.get(url, headers=headers)
        if resp.status_code == 404:
            raise FileNotFoundError(
                f"Object missing from Cloudflare R2 storage: {storage_path}"
            )
        if resp.status_code != 200:
            raise StorageServiceError(
                f"Cloudflare R2 download failed with HTTP {resp.status_code}."
            )

        temp_dir = Path(settings.storage_dir) / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_file = temp_dir / f"r2_{uuid.uuid4()}{suffix}"
        temp_file.write_bytes(resp.content)
        return temp_file

    async def delete_object(self, storage_path: str) -> None:
        """Delete an ``r2://`` object from Cloudflare R2 (ignores missing 404 objects)."""
        key = _r2_key_from_path(storage_path)
        url, access_key, secret = self._object_url(key)
        headers = _sigv4_headers(
            method="DELETE",
            url=url,
            access_key_id=access_key,
            secret_access_key=secret,
        )
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.delete(url, headers=headers)
        if resp.status_code not in (200, 202, 204, 404):
            logger.warning(
                f"Cloudflare R2 delete returned HTTP {resp.status_code} for {storage_path}"
            )


r2_storage_client = R2StorageClient()


async def resolve_readable_file(
    storage_path: str, suffix: str = ""
) -> tuple[Path, bool]:
    """
    Resolve a document ``storage_path`` to a readable local ``Path``.

    Returns ``(path, should_cleanup_temp)``. When ``storage_path`` is ``r2://...``,
    downloads it to a temporary local file and sets ``should_cleanup_temp=True``.
    """
    if is_r2_storage_path(storage_path):
        temp_path = await r2_storage_client.download_to_temp(
            storage_path, suffix=suffix
        )
        return temp_path, True

    local_path = Path(storage_path)
    if not local_path.exists():
        raise FileNotFoundError(f"Physical file missing on disk: {local_path}")
    return local_path, False


async def delete_stored_file(storage_path: str) -> None:
    """Delete a stored document binary from either local disk or Cloudflare R2."""
    if is_r2_storage_path(storage_path):
        await r2_storage_client.delete_object(storage_path)
        return

    if os.path.exists(storage_path):
        os.remove(storage_path)
