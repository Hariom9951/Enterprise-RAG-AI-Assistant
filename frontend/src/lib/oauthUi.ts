/**
 * Enterprise RAG AI Assistant — Frontend OAuth UI State & Redirect Helpers
 * =========================================================================
 * Pure helpers shared between Settings UI components and Node test suites.
 */

export type ProviderUiStatus =
  | "not_connected"
  | "connecting"
  | "connected"
  | "expired"
  | "connection_failed"
  | "disconnecting";

export type GitHubUiStatus = ProviderUiStatus;

export interface ProviderConnectionLike {
  provider: string;
  connection_status: "connected" | "expired" | "revoked";
}

export type GitHubConnectionLike = ProviderConnectionLike;

export const SUPPORTED_OAUTH_CONNECTORS = ["github", "google_drive"] as const;
export type SupportedOAuthConnector = (typeof SUPPORTED_OAUTH_CONNECTORS)[number];

export function formatOAuthProviderLabel(provider?: string | null): string {
  const norm = (provider || "").trim().toLowerCase();
  if (norm === "google_drive") return "Google Drive";
  if (norm === "github") return "GitHub";
  return norm || "Application";
}

/**
 * Derive explicit UI state for an OAuth Connected Application card.
 */
export function deriveProviderConnectionState(params: {
  provider: string;
  connection?: ProviderConnectionLike | null;
  connectingProvider: string | null;
  disconnectingProvider: string | null;
  failedProvider: string | null;
}): ProviderUiStatus {
  const {
    provider,
    connection,
    connectingProvider,
    disconnectingProvider,
    failedProvider,
  } = params;
  const target = provider.trim().toLowerCase();

  if (disconnectingProvider?.toLowerCase() === target) {
    return "disconnecting";
  }
  if (connectingProvider?.toLowerCase() === target) {
    return "connecting";
  }
  if (connection?.connection_status === "connected") {
    return "connected";
  }
  if (connection?.connection_status === "expired") {
    return "expired";
  }
  if (failedProvider?.toLowerCase() === target) {
    return "connection_failed";
  }
  return "not_connected";
}

/**
 * Backwards-compatible GitHub UI status helper.
 */
export function deriveGitHubConnectionState(params: {
  connection?: GitHubConnectionLike | null;
  connectingApp: boolean;
  disconnectingProvider: string | null;
  connectionFailed: boolean;
}): GitHubUiStatus {
  return deriveProviderConnectionState({
    provider: "github",
    connection: params.connection,
    connectingProvider: params.connectingApp ? "github" : null,
    disconnectingProvider: params.disconnectingProvider,
    failedProvider: params.connectionFailed ? "github" : null,
  });
}

/**
 * Build the frontend redirect destination sent to `/oauth/{provider}/authorize`.
 * Uses the active browser origin so local and production flows always return to Settings.
 */
export function buildOAuthRedirectTarget(origin?: string | null): string {
  const cleaned = typeof origin === "string" ? origin.trim().replace(/\/+$/, "") : "";
  if (cleaned && (cleaned.startsWith("http://") || cleaned.startsWith("https://"))) {
    return `${cleaned}/settings`;
  }
  return "/settings";
}

export function buildGitHubRedirectTarget(origin?: string | null): string {
  return buildOAuthRedirectTarget(origin);
}

/**
 * Verify that a backend-returned authorization URL uses HTTPS and matches the expected provider host.
 */
export function isSafeProviderAuthorizeUrl(
  provider: string,
  url?: string | null
): boolean {
  if (!url || typeof url !== "string") {
    return false;
  }
  try {
    const parsed = new URL(url.trim());
    if (parsed.protocol !== "https:") return false;
    const host = parsed.hostname.toLowerCase();
    const normProvider = provider.trim().toLowerCase();

    if (normProvider === "github") {
      return host === "github.com" && parsed.pathname.startsWith("/login/oauth/authorize");
    }
    if (normProvider === "google_drive") {
      return (
        host === "accounts.google.com" &&
        parsed.pathname.startsWith("/o/oauth2/")
      );
    }
    return false;
  } catch {
    return false;
  }
}

export function isSafeGitHubAuthorizeUrl(url?: string | null): boolean {
  return isSafeProviderAuthorizeUrl("github", url);
}
