"""
Enterprise RAG AI Assistant — Production Security Middleware
============================================================
Includes:
  1. SecurityHeadersMiddleware - HTTP headers (CSP, HSTS, X-Frame-Options, etc.)
  2. RequestBodySizeLimitMiddleware - Enforce strict JSON payload size limits
"""

from __future__ import annotations

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.types import ASGIApp

from app.config.settings import settings


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Adds security headers to every response to protect against web vulnerabilities."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    @staticmethod
    def _build_csp_policy(request_path: str) -> str:
        """Build a strict Content-Security-Policy tailored to environment and route."""
        raw_origins = settings.allowed_origins
        if isinstance(raw_origins, str):
            origins_list = [o.strip() for o in raw_origins.split(",") if o.strip()]
        else:
            origins_list = [o.strip() for o in raw_origins if o.strip()]

        explicit_origins = [o for o in origins_list if o != "*"]
        docs_paths = {p for p in (settings.docs_url, settings.redoc_url) if p}
        is_docs_route = request_path in docs_paths

        if settings.is_production:
            script_src = (
                "script-src 'self' cdn.jsdelivr.net 'unsafe-inline'"
                if is_docs_route
                else "script-src 'self'"
            )
            img_src = (
                "img-src 'self' data: fastapi.tiangolo.com"
                if is_docs_route
                else "img-src 'self' data:"
            )
            style_src = (
                "style-src 'self' cdn.jsdelivr.net 'unsafe-inline'"
                if is_docs_route
                else "style-src 'self'"
            )
            connect_sources = ["'self'", *explicit_origins]
        else:
            script_src = "script-src 'self' cdn.jsdelivr.net 'unsafe-inline'"
            img_src = "img-src 'self' data: fastapi.tiangolo.com"
            style_src = "style-src 'self' cdn.jsdelivr.net 'unsafe-inline'"
            dev_origins = ["http://localhost:8000", "http://127.0.0.1:8000"]
            connect_sources = list(
                dict.fromkeys(["'self'", *explicit_origins, *dev_origins])
            )

        connect_src = f"connect-src {' '.join(connect_sources)}"
        return (
            "default-src 'self'; "
            f"{script_src}; "
            f"{style_src}; "
            f"{img_src}; "
            f"{connect_src}; "
            "base-uri 'self'; "
            "frame-ancestors 'none'; "
            "object-src 'none'"
        )

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        response: Response = await call_next(request)

        # Prevent clickjacking
        response.headers["X-Frame-Options"] = "DENY"

        # Prevent MIME type sniffing
        response.headers["X-Content-Type-Options"] = "nosniff"

        # Strict Referrer policy
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"

        # HSTS (Strict Transport Security) - enforced only in production
        if settings.is_production:
            response.headers["Strict-Transport-Security"] = (
                "max-age=63072000; includeSubDomains; preload"
            )

        response.headers["Content-Security-Policy"] = self._build_csp_policy(
            request.url.path
        )

        # Permissions policy
        response.headers["Permissions-Policy"] = (
            "geolocation=(), microphone=(), camera=(), payment=()"
        )

        return response


class RequestBodySizeLimitMiddleware(BaseHTTPMiddleware):
    """Restricts the maximum allowed HTTP request payload size to prevent DoS."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        # Exclude file upload path which is independently checked and limited in the service layer
        is_upload_path = "/documents/upload" in request.url.path

        if not is_upload_path:
            content_length = request.headers.get("content-length")
            if content_length:
                try:
                    size = int(content_length)
                    max_size = settings.max_request_body_size_bytes
                    if size > max_size:
                        return JSONResponse(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            content={
                                "error": {
                                    "code": "PAYLOAD_TOO_LARGE",
                                    "message": f"Request payload size exceeds the limit of {max_size} bytes.",
                                }
                            },
                        )
                except ValueError:
                    return JSONResponse(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        content={
                            "error": {
                                "code": "BAD_REQUEST",
                                "message": "Invalid Content-Length header.",
                            }
                        },
                    )

        return await call_next(request)
