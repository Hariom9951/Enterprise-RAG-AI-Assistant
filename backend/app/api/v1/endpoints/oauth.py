"""
Enterprise RAG AI Assistant — OAuth Foundation Router
======================================================
Exposes user connection management, authorization initiation, and callback handling
for active personal-application integrations (GitHub and Google Drive).
Other providers (Gmail, LinkedIn) remain 501 stubs until later phases.
"""

from __future__ import annotations

import uuid
from typing import Any
from urllib.parse import quote_plus

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import RedirectResponse
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import settings
from app.core.encryption import KeyConfigurationError
from app.db.session import get_db
from app.dependencies import get_current_user, get_optional_current_user
from app.models.oauth_models import VALID_PROVIDERS
from app.models.user import User
from app.schemas.oauth import (
    OAuthAuthorizeResponse,
    OAuthCallbackRequest,
    OAuthCallbackResponse,
    OAuthConnectionStatusResponse,
    OAuthDisconnectResponse,
)
from app.services.github_oauth_service import (
    GitHubOAuthConfigurationError,
    GitHubOAuthExchangeError,
    GitHubOAuthInsufficientScopeError,
    GitHubOAuthNetworkError,
    GitHubOAuthResponseError,
    github_oauth_service,
)
from app.services.google_drive_oauth_service import (
    GoogleDriveOAuthConfigurationError,
    GoogleDriveOAuthExchangeError,
    GoogleDriveOAuthInsufficientScopeError,
    GoogleDriveOAuthNetworkError,
    GoogleDriveOAuthResponseError,
    google_drive_oauth_service,
)
from app.services.oauth_state_service import (
    OAuthInvalidRedirectError,
    OAuthSecurityError,
    OAuthStateData,
    OAuthStateMismatchError,
    OAuthStateReplayOrNotFoundError,
    OAuthStateStorageError,
    oauth_state_service,
)
from app.services.oauth_vault_service import OAuthVaultService

router = APIRouter()
_vault_service = OAuthVaultService()


ACTIVE_OAUTH_PROVIDERS: frozenset[str] = frozenset({"github", "google_drive"})
PROVIDER_DISPLAY_NAMES: dict[str, str] = {
    "github": "GitHub",
    "google_drive": "Google Drive",
}


def _validate_active_provider(provider: str, stub_action: str) -> str:
    """Validate provider allowlist and ensure provider is active (GitHub or Google Drive)."""
    norm_provider = provider.lower().strip()
    if norm_provider not in VALID_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported OAuth provider: {provider!r}. Must be one of: {sorted(VALID_PROVIDERS)}.",
        )
    if norm_provider not in ACTIVE_OAUTH_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=f"Provider OAuth {stub_action} for '{provider}' will be activated in Phase 5.6.3+.",
        )
    return norm_provider


async def _consume_oauth_state(
    state: str, provider: str, user_id: uuid.UUID
) -> OAuthStateData:
    """Consume OAuth state atomically with strict tenant and provider binding."""
    try:
        return await oauth_state_service.consume_state(
            state=state,
            expected_provider=provider,
            expected_user_id=user_id,
        )
    except OAuthStateMismatchError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"OAuth state mismatch or invalid user session: {exc}",
        ) from exc
    except OAuthStateReplayOrNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"OAuth state is invalid, expired, or already consumed: {exc}",
        ) from exc
    except OAuthStateStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"OAuth state storage unavailable: {exc}",
        ) from exc


async def _exchange_provider_code(
    provider: str,
    code: str,
    state_data: OAuthStateData,
) -> dict[str, Any]:
    """Exchange provider authorization code for tokens and validate scopes."""
    callback_url = settings.get_oauth_callback_url(provider)
    try:
        if provider == "google_drive":
            return await google_drive_oauth_service.exchange_code_for_token(
                code=code,
                redirect_uri=callback_url,
                code_verifier=state_data.code_verifier,
                required_scopes=settings.google_drive_scopes_list,
            )
        return await github_oauth_service.exchange_code_for_token(
            code=code,
            redirect_uri=callback_url,
            required_scopes=settings.github_scopes_list,
        )
    except (
        GitHubOAuthConfigurationError,
        GoogleDriveOAuthConfigurationError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except (
        GitHubOAuthInsufficientScopeError,
        GitHubOAuthExchangeError,
        GoogleDriveOAuthInsufficientScopeError,
        GoogleDriveOAuthExchangeError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (
        GitHubOAuthNetworkError,
        GitHubOAuthResponseError,
        GoogleDriveOAuthNetworkError,
        GoogleDriveOAuthResponseError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


async def _store_provider_tokens(
    db: AsyncSession,
    user_id: uuid.UUID,
    provider: str,
    token_data: dict[str, Any],
    context_label: str,
) -> None:
    """Persist encrypted OAuth credentials into the credential vault."""
    try:
        await _vault_service.store_tokens(
            db=db,
            user_id=user_id,
            provider=provider,
            access_token=token_data["access_token"],
            refresh_token=token_data.get("refresh_token"),
            scopes=token_data.get("scopes", []),
            expires_at=token_data.get("expires_at"),
        )
    except KeyConfigurationError as exc:
        logger.error(
            f"[{context_label}] OAuth vault encryption key misconfigured: {exc}"
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OAuth credential encryption (ENCRYPTION_MASTER_KEY) is not configured on this server.",
        ) from exc
    except Exception as exc:
        logger.error(f"[{context_label}] Failed to store encrypted credentials: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store encrypted credentials.",
        ) from exc


def _resolve_frontend_redirect_target(redirect_url: str) -> str:
    """
    Resolve relative frontend redirect destinations against configured FRONTEND_URL
    so cross-origin deployments bounce back to the SPA origin rather than the API host.
    When FRONTEND_URL is unset, preserves relative paths cleanly.
    """
    cleaned = (redirect_url or "/settings").strip() or "/settings"
    if (
        cleaned.startswith("/")
        and settings.frontend_url
        and settings.frontend_url.strip()
    ):
        return f"{settings.frontend_url.rstrip('/')}{cleaned}"
    return cleaned


def _append_query_params(base_url: str, query_str: str) -> str:
    """Append query parameters cleanly whether or not base_url already has a query string."""
    separator = "&" if "?" in base_url else "?"
    return f"{base_url}{separator}{query_str}"


async def _handle_oauth_error_response(
    provider: str,
    error: str,
    error_description: str | None,
    state: str | None,
    wants_browser_redirect: bool,
) -> RedirectResponse:
    """Handle provider-reported OAuth errors for browser redirects or raise HTTP 400."""
    safe_redirect = "/settings"
    if state:
        try:
            state_data = await oauth_state_service.consume_state(
                state=state,
                expected_provider=provider,
                expected_user_id=None,
            )
            safe_redirect = state_data.frontend_redirect_url
        except Exception:
            pass

    err_desc = error_description or error
    label = PROVIDER_DISPLAY_NAMES.get(provider, provider)
    if wants_browser_redirect:
        target = _resolve_frontend_redirect_target(safe_redirect)
        dest = _append_query_params(
            target,
            f"provider={quote_plus(provider)}&status=error&error={quote_plus(error)}",
        )
        return RedirectResponse(url=dest, status_code=status.HTTP_303_SEE_OTHER)
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"{label} OAuth authorization failed: {err_desc}",
    )


@router.get(
    "/connections",
    response_model=OAuthConnectionStatusResponse,
    summary="List connected personal applications",
    description="Retrieve safe connection metadata and statuses for all apps linked to the current user.",
)
async def list_user_connections(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OAuthConnectionStatusResponse:
    """Return all personal app connections for the authenticated user without sensitive tokens."""
    return await _vault_service.list_connections(db=db, user_id=current_user.id)


@router.post(
    "/{provider}/disconnect",
    response_model=OAuthDisconnectResponse,
    summary="Disconnect a personal application",
    description="Revoke stored credentials and mark the connection as revoked in the OAuth vault.",
)
async def disconnect_provider(
    provider: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OAuthDisconnectResponse:
    """Locally revoke personal application credentials for the authenticated user."""
    norm_provider = provider.lower().strip()
    if norm_provider not in VALID_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported OAuth provider: {provider!r}. Must be one of: {sorted(VALID_PROVIDERS)}.",
        )

    success = await _vault_service.revoke_connection(
        db=db,
        user_id=current_user.id,
        provider=norm_provider,
    )

    if not success:
        return OAuthDisconnectResponse(
            success=False,
            provider=norm_provider,
            message=f"No active connection found for provider '{norm_provider}'.",
        )

    return OAuthDisconnectResponse(
        success=True,
        provider=norm_provider,
        message=f"Successfully disconnected provider '{norm_provider}'.",
    )


@router.get(
    "/{provider}/authorize",
    response_model=OAuthAuthorizeResponse,
    summary="Initiate OAuth authorization flow",
    description="Generate secure state and return third-party OAuth authorization URL.",
)
async def oauth_authorize(
    provider: str,
    frontend_redirect_url: str | None = Query(
        default=None,
        description="Optional safe post-auth redirect URL (e.g. '/settings').",
    ),
    redirect: bool = Query(
        default=False,
        description="If True, return HTTP 307 redirect instead of JSON.",
    ),
    current_user: User | None = Depends(get_optional_current_user),
) -> OAuthAuthorizeResponse | RedirectResponse:
    """
    Generate cryptographically random state and construct the provider authorization URL.
    Requires an authenticated user session.
    """
    norm_provider = _validate_active_provider(provider, "authorization flow")

    if current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required to initiate OAuth flow.",
        )

    # Check that provider client credentials are configured
    try:
        if norm_provider == "google_drive":
            google_drive_oauth_service.validate_configuration()
        else:
            github_oauth_service.validate_configuration()
    except (
        GitHubOAuthConfigurationError,
        GoogleDriveOAuthConfigurationError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    # Generate short-lived, single-use state (+ PKCE S256) bound to user and provider
    try:
        state_res = await oauth_state_service.create_state(
            user_id=current_user.id,
            provider=norm_provider,
            frontend_redirect_url=frontend_redirect_url,
        )
    except OAuthInvalidRedirectError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except OAuthSecurityError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    callback_url = settings.get_oauth_callback_url(norm_provider)
    if norm_provider == "google_drive":
        auth_url = google_drive_oauth_service.get_authorization_url(
            state=state_res.state,
            redirect_uri=callback_url,
            code_challenge=state_res.code_challenge,
            code_challenge_method=state_res.code_challenge_method,
        )
    else:
        auth_url = github_oauth_service.get_authorization_url(
            state=state_res.state,
            redirect_uri=callback_url,
        )

    if redirect:
        return RedirectResponse(
            url=auth_url, status_code=status.HTTP_307_TEMPORARY_REDIRECT
        )

    return OAuthAuthorizeResponse(
        authorization_url=auth_url,
        provider=norm_provider,
        state=state_res.state,
    )


@router.get(
    "/{provider}/callback",
    response_model=OAuthCallbackResponse,
    summary="OAuth callback handler",
    description="Exchange authorization code, validate scopes, and persist encrypted credentials.",
)
async def oauth_callback(
    provider: str,
    request: Request,
    code: str | None = Query(default=None, description="OAuth authorization code."),
    state: str | None = Query(default=None, description="OAuth state parameter."),
    error: str | None = Query(
        default=None, description="Provider error code (e.g. access_denied)."
    ),
    error_description: str | None = Query(
        default=None, description="Provider error description."
    ),
    redirect: bool = Query(
        default=False,
        description="If True, return HTTP 303 redirect instead of JSON.",
    ),
    current_user: User | None = Depends(get_optional_current_user),
    db: AsyncSession = Depends(get_db),
) -> OAuthCallbackResponse | RedirectResponse:
    """
    Process OAuth authorization callback:
    - Atomically consumes state to prevent replay attacks.
    - Validates user and provider binding.
    - Exchanges authorization code for access token via confidential client flow.
    - Validates granted scopes.
    - Stores encrypted tokens via OAuthVaultService.
    """
    norm_provider = _validate_active_provider(provider, "callback handler")
    label = PROVIDER_DISPLAY_NAMES.get(norm_provider, norm_provider)

    accept_header = request.headers.get("accept", "")
    wants_browser_redirect = redirect or (
        "text/html" in accept_header and "application/json" not in accept_header
    )

    # 1. Handle user consent denial or provider-reported error
    if error:
        return await _handle_oauth_error_response(
            provider=norm_provider,
            error=error,
            error_description=error_description,
            state=state,
            wants_browser_redirect=wants_browser_redirect,
        )

    # 2. Assert code and state presence
    if not code or not code.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required OAuth 'code' parameter.",
        )
    if not state or not state.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing required OAuth 'state' parameter.",
        )

    # 3. Account-linking guard: NEVER silently link credentials when unauthenticated!
    if current_user is None:
        if wants_browser_redirect:
            # Safe browser handoff: redirect unauthenticated browser navigations to frontend
            # handoff destination so the authenticated frontend SPA can submit the exchange
            # with its active session JWT. State is preserved and code is NOT exchanged.
            safe_redirect = await oauth_state_service.peek_redirect_url(
                state=state, expected_provider=norm_provider
            )
            target = _resolve_frontend_redirect_target(safe_redirect)
            dest = _append_query_params(
                target,
                f"provider={quote_plus(norm_provider)}&code={quote_plus(code)}&state={quote_plus(state)}&action=link",
            )
            return RedirectResponse(url=dest, status_code=status.HTTP_303_SEE_OTHER)
        # Direct API calls without authentication MUST be rejected to prevent account-linking hijacks
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required to complete OAuth connection.",
        )

    # 4. Authenticated request: atomically consume and validate state with strict tenant binding
    state_data = await _consume_oauth_state(
        state=state, provider=norm_provider, user_id=current_user.id
    )
    safe_redirect_url = state_data.frontend_redirect_url

    # 5. Exchange authorization code with provider (+ PKCE verifier if applicable)
    token_data = await _exchange_provider_code(
        provider=norm_provider,
        code=code,
        state_data=state_data,
    )

    # 6. Persist encrypted credentials into vault (AES-256-GCM + AAD)
    await _store_provider_tokens(
        db=db,
        user_id=current_user.id,
        provider=norm_provider,
        token_data=token_data,
        context_label="oauth_callback",
    )

    # 7. Response dispatch (303 Redirect for browsers vs. JSON for API clients)
    if wants_browser_redirect:
        target = _resolve_frontend_redirect_target(safe_redirect_url)
        dest_url = _append_query_params(
            target, f"provider={quote_plus(norm_provider)}&status=connected"
        )
        return RedirectResponse(url=dest_url, status_code=status.HTTP_303_SEE_OTHER)

    return OAuthCallbackResponse(
        success=True,
        provider=norm_provider,
        message=f"Successfully connected {label} application.",
        redirect_url=safe_redirect_url,
    )


@router.post(
    "/{provider}/callback",
    response_model=OAuthCallbackResponse,
    summary="Complete OAuth connection (authenticated)",
    description="Exchange authorization code, validate scopes, and persist encrypted credentials with strict user binding.",
)
async def oauth_callback_post(
    provider: str,
    payload: OAuthCallbackRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OAuthCallbackResponse:
    """
    Process authenticated OAuth authorization code submission from frontend SPA.
    Atomically consumes state, verifies caller matches state owner, exchanges code,
    and stores encrypted credentials in vault.
    """
    norm_provider = _validate_active_provider(provider, "callback handler")
    label = PROVIDER_DISPLAY_NAMES.get(norm_provider, norm_provider)

    # Atomically consume and validate state with strict tenant user binding
    state_data = await _consume_oauth_state(
        state=payload.state, provider=norm_provider, user_id=current_user.id
    )
    token_data = await _exchange_provider_code(
        provider=norm_provider,
        code=payload.code,
        state_data=state_data,
    )
    await _store_provider_tokens(
        db=db,
        user_id=current_user.id,
        provider=norm_provider,
        token_data=token_data,
        context_label="oauth_callback_post",
    )

    return OAuthCallbackResponse(
        success=True,
        provider=norm_provider,
        message=f"Successfully connected {label} application.",
        redirect_url=state_data.frontend_redirect_url,
    )
