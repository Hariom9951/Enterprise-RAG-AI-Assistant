/**
 * Enterprise RAG AI Assistant — Auth Helper
 * ==========================================
 * Typed utilities for JWT token management in the browser.
 *
 * Tokens are stored in localStorage for simplicity in Phase 2.
 * Phase 5 will migrate to httpOnly cookies for XSS protection.
 */

const ACCESS_TOKEN_KEY = "rag_access_token";
const REFRESH_TOKEN_KEY = "rag_refresh_token";

// =============================================================================
// Token Storage
// =============================================================================

export function getAccessToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem(ACCESS_TOKEN_KEY);
}

export function getRefreshToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem(REFRESH_TOKEN_KEY);
}

export function setTokens(accessToken: string, refreshToken: string): void {
  if (typeof window === "undefined") return;
  if (!accessToken.trim() || !refreshToken.trim()) return;
  localStorage.setItem(ACCESS_TOKEN_KEY, accessToken);
  localStorage.setItem(REFRESH_TOKEN_KEY, refreshToken);
}

export function clearTokens(): void {
  if (typeof window === "undefined") return;
  localStorage.removeItem(ACCESS_TOKEN_KEY);
  localStorage.removeItem(REFRESH_TOKEN_KEY);
}

export function isAuthenticated(): boolean {
  return getAccessToken() !== null;
}

export function shouldSkipAuthRefresh(path: string): boolean {
  return (
    path.startsWith("/auth/login") ||
    path.startsWith("/auth/register") ||
    path.startsWith("/auth/refresh") ||
    path.startsWith("/auth/logout")
  );
}

export interface AuthFetchDeps {
  apiBase: string;
  fetchImpl: typeof fetch;
  getAccessToken: () => string | null;
  getRefreshToken: () => string | null;
  setTokens: (access: string, refresh: string) => void;
  clearTokens: () => void;
  onAuthFailure?: () => void;
}

export function createAuthFetch(deps: AuthFetchDeps) {
  let refreshInFlight: Promise<string | null> | null = null;

  async function refreshAccessTokenOnce(): Promise<string | null> {
    if (refreshInFlight) return refreshInFlight;

    const refreshToken = deps.getRefreshToken();
    if (!refreshToken) return null;

    refreshInFlight = (async () => {
      try {
        const res = await deps.fetchImpl(`${deps.apiBase}/auth/refresh`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ refresh_token: refreshToken }),
        });
        if (!res.ok) return null;
        const data = (await res.json()) as {
          access_token?: string;
          refresh_token?: string;
        };
        if (!data.access_token || !data.refresh_token) return null;
        deps.setTokens(data.access_token, data.refresh_token);
        return data.access_token;
      } catch {
        return null;
      } finally {
        refreshInFlight = null;
      }
    })();

    return refreshInFlight;
  }

  return async function authFetch(
    path: string,
    options: RequestInit = {},
    defaultJsonContentType: boolean = true
  ): Promise<Response> {
    const buildHeaders = (token: string | null): Record<string, string> => {
      const headers: Record<string, string> = {
        ...(defaultJsonContentType && !(options.body instanceof FormData)
          ? { "Content-Type": "application/json" }
          : {}),
        ...(options.headers as Record<string, string>),
      };
      if (token) {
        headers["Authorization"] = `Bearer ${token}`;
      }
      return headers;
    };

    let response = await deps.fetchImpl(`${deps.apiBase}${path}`, {
      ...options,
      headers: buildHeaders(deps.getAccessToken()),
    });

    if (response.status === 401 && !shouldSkipAuthRefresh(path)) {
      const newAccessToken = await refreshAccessTokenOnce();
      if (newAccessToken) {
        response = await deps.fetchImpl(`${deps.apiBase}${path}`, {
          ...options,
          headers: buildHeaders(newAccessToken),
        });
      }

      if (response.status === 401) {
        deps.clearTokens();
        deps.onAuthFailure?.();
      }
    }

    return response;
  };
}
