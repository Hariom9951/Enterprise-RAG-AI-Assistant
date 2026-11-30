"""
Enterprise RAG AI Assistant — Google Drive OAuth 2.0 Flow Service
==================================================================
Implements Google OAuth 2.0 Authorization Code Flow with PKCE (RFC 7636),
read-only Drive scope enforcement, token exchange, and access-token refresh
for GoogleDriveSearchTool.

Protocol & Security Specifications:
- Endpoints:
    Authorization: https://accounts.google.com/o/oauth2/v2/auth
    Token Exchange / Refresh: https://oauth2.googleapis.com/token
- Scopes:
    Read-only access only: https://www.googleapis.com/auth/drive.readonly
- PKCE:
    Includes code_challenge (S256) on authorize and code_verifier on token exchange.
- Security Guarantees:
    - Client secrets, authorization codes, and tokens are NEVER logged.
    - Granted scopes are validated before storing credentials.
    - 15-second strict timeout enforced on outbound token requests.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Final
from urllib.parse import urlencode

import httpx
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import settings
from app.services.oauth_vault_service import InactiveConnectionError, OAuthVaultService

GOOGLE_AUTHORIZE_URL: Final[str] = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL: Final[str] = "https://oauth2.googleapis.com/token"
DEFAULT_GOOGLE_DRIVE_SCOPES: Final[list[str]] = [
    "https://www.googleapis.com/auth/drive.readonly"
]
GOOGLE_TOKEN_TIMEOUT_SECONDS: Final[float] = 15.0

_ACCEPTED_DRIVE_READONLY_SCOPES: Final[frozenset[str]] = frozenset(
    {
        "https://www.googleapis.com/auth/drive.readonly",
        "drive.readonly",
    }
)


def get_default_google_drive_scopes() -> list[str]:
    """Retrieve configured read-only Google Drive OAuth scopes from settings."""
    try:
        scopes = settings.google_drive_scopes_list
        return scopes if scopes else list(DEFAULT_GOOGLE_DRIVE_SCOPES)
    except Exception:
        return list(DEFAULT_GOOGLE_DRIVE_SCOPES)


class GoogleDriveOAuthError(Exception):
    """Base exception for Google Drive OAuth operations."""


class GoogleDriveOAuthConfigurationError(GoogleDriveOAuthError):
    """Raised when Google client ID or client secret is unconfigured."""


class GoogleDriveOAuthNetworkError(GoogleDriveOAuthError):
    """Raised when communication with Google OAuth endpoints fails or times out."""


class GoogleDriveOAuthResponseError(GoogleDriveOAuthError):
    """Raised when Google returns malformed responses, HTTP >= 400, or missing tokens."""


class GoogleDriveOAuthExchangeError(GoogleDriveOAuthError):
    """Raised when Google rejects code exchange or refresh token (e.g. invalid_grant)."""

    def __init__(
        self,
        message: str,
        error_code: str = "unknown_error",
        error_description: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.error_description = error_description or error_code


class GoogleDriveOAuthInsufficientScopeError(GoogleDriveOAuthError):
    """Raised when the user did not grant the required read-only Drive scope."""

    def __init__(
        self,
        message: str,
        required_scopes: list[str],
        granted_scopes: list[str],
    ) -> None:
        super().__init__(message)
        self.required_scopes = required_scopes
        self.granted_scopes = granted_scopes


class GoogleDriveOAuthService:
    """
    Manages Google OAuth 2.0 Web Application + PKCE flow for read-only Drive access.
    """

    def validate_configuration(self) -> None:
        """
        Verify GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET are configured.
        Raises GoogleDriveOAuthConfigurationError if missing or empty.
        """
        if not settings.google_client_id or not settings.google_client_id.strip():
            raise GoogleDriveOAuthConfigurationError(
                "Google client ID (GOOGLE_CLIENT_ID) is not configured on this server."
            )
        if (
            not settings.google_client_secret
            or not settings.google_client_secret.get_secret_value().strip()
        ):
            raise GoogleDriveOAuthConfigurationError(
                "Google client secret (GOOGLE_CLIENT_SECRET) is not configured on this server."
            )

    def _get_client_credentials(self) -> tuple[str, str]:
        self.validate_configuration()
        client_id = (settings.google_client_id or "").strip()
        client_secret = (
            settings.google_client_secret.get_secret_value().strip()
            if settings.google_client_secret is not None
            else ""
        )
        return client_id, client_secret

    def get_authorization_url(
        self,
        state: str,
        redirect_uri: str,
        code_challenge: str | None = None,
        code_challenge_method: str = "S256",
        scopes: list[str] | None = None,
    ) -> str:
        """
        Build Google OAuth 2.0 authorization URL with offline access and optional PKCE.
        """
        client_id, _ = self._get_client_credentials()

        if not state or not state.strip():
            raise ValueError("OAuth state parameter cannot be empty.")
        if not redirect_uri or not redirect_uri.strip():
            raise ValueError("OAuth redirect_uri parameter cannot be empty.")

        target_scopes = (
            scopes if scopes is not None else get_default_google_drive_scopes()
        )
        params: dict[str, str] = {
            "client_id": client_id,
            "redirect_uri": redirect_uri.strip(),
            "response_type": "code",
            "scope": " ".join(target_scopes),
            "state": state.strip(),
            "access_type": "offline",
            "prompt": "consent",
        }
        if code_challenge and code_challenge.strip():
            params["code_challenge"] = code_challenge.strip()
            params["code_challenge_method"] = code_challenge_method

        return f"{GOOGLE_AUTHORIZE_URL}?{urlencode(params)}"

    async def _post_token_endpoint(
        self,
        form_data: dict[str, str],
        action_label: str,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """POST form-encoded parameters to Google's token endpoint with strict timeout."""
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "NexusAI-Enterprise-Assistant",
        }
        try:
            if client is not None:
                resp = await client.post(
                    GOOGLE_TOKEN_URL,
                    data=form_data,
                    headers=headers,
                )
            else:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(GOOGLE_TOKEN_TIMEOUT_SECONDS)
                ) as default_client:
                    resp = await default_client.post(
                        GOOGLE_TOKEN_URL,
                        data=form_data,
                        headers=headers,
                    )
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            logger.warning(
                "[google_drive_oauth] Network error during {}: {}",
                action_label,
                type(exc).__name__,
            )
            raise GoogleDriveOAuthNetworkError(
                f"Failed to communicate with Google OAuth server: {type(exc).__name__}"
            ) from exc

        try:
            data = resp.json()
        except Exception as exc:
            if resp.status_code >= 400:
                raise GoogleDriveOAuthResponseError(
                    f"Google OAuth server returned HTTP {resp.status_code}."
                ) from exc
            raise GoogleDriveOAuthResponseError(
                "Invalid JSON received from Google OAuth token endpoint."
            ) from exc

        if not isinstance(data, dict):
            raise GoogleDriveOAuthResponseError(
                "Unexpected non-object payload received from Google OAuth token endpoint."
            )

        if "error" in data:
            err_code = str(data.get("error", "unknown_error"))
            err_desc = str(data.get("error_description") or err_code)
            logger.warning(
                "[google_drive_oauth] {} rejected by Google: {}",
                action_label,
                err_code,
            )
            raise GoogleDriveOAuthExchangeError(
                message=f"Google OAuth {action_label} rejected: {err_desc}",
                error_code=err_code,
                error_description=err_desc,
            )

        if resp.status_code >= 400:
            raise GoogleDriveOAuthResponseError(
                f"Google OAuth server returned HTTP {resp.status_code}."
            )

        return data

    def _parse_token_payload(
        self,
        data: dict[str, Any],
        required_scopes: list[str] | None,
        validate_scopes: bool,
    ) -> dict[str, Any]:
        """Validate access_token, expiry, optional refresh_token, and granted scopes."""
        access_token = data.get("access_token")
        if (
            not access_token
            or not isinstance(access_token, str)
            or not access_token.strip()
        ):
            raise GoogleDriveOAuthResponseError(
                "Google OAuth response did not contain an access_token."
            )

        raw_scope = str(data.get("scope") or "").replace(",", " ")
        granted_scopes = [s.strip() for s in raw_scope.split() if s.strip()]

        if validate_scopes:
            target_required = (
                required_scopes
                if required_scopes is not None
                else get_default_google_drive_scopes()
            )
            has_drive_scope = any(
                s in _ACCEPTED_DRIVE_READONLY_SCOPES or s in target_required
                for s in granted_scopes
            )
            if not has_drive_scope:
                logger.warning(
                    "[google_drive_oauth] User granted insufficient scopes: required '{}', granted '{}'",
                    target_required,
                    granted_scopes,
                )
                raise GoogleDriveOAuthInsufficientScopeError(
                    "Insufficient Google Drive permissions granted: read-only scope "
                    "'https://www.googleapis.com/auth/drive.readonly' is required.",
                    required_scopes=target_required,
                    granted_scopes=granted_scopes,
                )

        expires_in = data.get("expires_in")
        expires_at: datetime | None = None
        if isinstance(expires_in, int | float) and expires_in > 0:
            expires_at = datetime.now(UTC) + timedelta(seconds=int(expires_in))

        raw_refresh = data.get("refresh_token")
        refresh_token = (
            raw_refresh.strip()
            if isinstance(raw_refresh, str) and raw_refresh.strip()
            else None
        )

        return {
            "access_token": access_token.strip(),
            "refresh_token": refresh_token,
            "token_type": str(data.get("token_type") or "Bearer"),
            "scopes": granted_scopes or get_default_google_drive_scopes(),
            "expires_at": expires_at,
        }

    async def exchange_code_for_token(
        self,
        code: str,
        redirect_uri: str,
        code_verifier: str | None = None,
        required_scopes: list[str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Exchange Google authorization code (+ PKCE verifier) for access and refresh tokens."""
        client_id, client_secret = self._get_client_credentials()

        if not code or not code.strip():
            raise ValueError("Authorization code cannot be empty.")

        form_data = {
            "client_id": client_id,
            "client_secret": client_secret,
            "code": code.strip(),
            "redirect_uri": redirect_uri.strip(),
            "grant_type": "authorization_code",
        }
        if code_verifier and code_verifier.strip():
            form_data["code_verifier"] = code_verifier.strip()

        data = await self._post_token_endpoint(
            form_data=form_data,
            action_label="token exchange",
            client=client,
        )
        return self._parse_token_payload(
            data=data,
            required_scopes=required_scopes,
            validate_scopes=True,
        )

    async def refresh_access_token(
        self,
        refresh_token: str,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Use a stored refresh token to obtain a fresh Google Drive access token."""
        client_id, client_secret = self._get_client_credentials()

        if not refresh_token or not refresh_token.strip():
            raise ValueError("Refresh token cannot be empty.")

        form_data = {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token.strip(),
            "grant_type": "refresh_token",
        }
        data = await self._post_token_endpoint(
            form_data=form_data,
            action_label="token refresh",
            client=client,
        )
        # Google refresh responses sometimes omit 'scope'; allow existing vault scopes fallback.
        validate_scopes = bool(data.get("scope"))
        return self._parse_token_payload(
            data=data,
            required_scopes=None,
            validate_scopes=validate_scopes,
        )

    async def refresh_user_credentials(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        vault_service: OAuthVaultService | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """
        Refresh and re-encrypt Google Drive access tokens for an owning user.
        Marks the vault record expired cleanly if Google rejects the refresh token.
        """
        vault = vault_service or OAuthVaultService()
        refresh_creds = await vault.get_credentials_for_refresh(
            db=db,
            user_id=user_id,
            provider="google_drive",
        )
        if refresh_creds is None:
            raise InactiveConnectionError(
                "No active Google Drive refresh token is available. "
                "Please reconnect your Google Drive account in Settings."
            )

        refresh_token = str(refresh_creds["refresh_token"])
        existing_scopes = list(refresh_creds.get("scopes") or [])
        try:
            refreshed = await self.refresh_access_token(
                refresh_token=refresh_token,
                client=client,
            )
        except GoogleDriveOAuthExchangeError as exc:
            if exc.error_code in ("invalid_grant", "unauthorized_client"):
                await vault.mark_connection_expired(
                    db=db, user_id=user_id, provider="google_drive"
                )
                await db.flush()
            raise

        effective_scopes = refreshed.get("scopes") or existing_scopes
        # Preserve original scopes if refresh omitted 'scope'
        if not refreshed.get("scopes") and existing_scopes:
            effective_scopes = existing_scopes

        await vault.store_tokens(
            db=db,
            user_id=user_id,
            provider="google_drive",
            access_token=refreshed["access_token"],
            refresh_token=refreshed.get("refresh_token") or refresh_token,
            scopes=effective_scopes,
            expires_at=refreshed.get("expires_at"),
        )
        await db.flush()

        return {
            "provider": "google_drive",
            "access_token": refreshed["access_token"],
            "refresh_token": refreshed.get("refresh_token") or refresh_token,
            "scopes": effective_scopes,
            "expires_at": refreshed.get("expires_at"),
            "status": "connected",
        }


google_drive_oauth_service = GoogleDriveOAuthService()
