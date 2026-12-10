/**
 * Enterprise RAG AI Assistant — Frontend LLM Provider & Model Helpers
 * ====================================================================
 * Shared client-side provider/model resolution helpers (zero API keys stored).
 */

import type { LLMProviderStatusItem } from "@/lib/api";

export interface SavedRagSettings {
  provider?: string;
  model?: string;
}

const DEFAULT_FALLBACK_MODELS: Record<string, string[]> = {
  gemini: ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"],
  groq: [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
  ],
};

export function formatProviderDisplayName(provider?: string | null): string {
  const norm = (provider || "gemini").trim().toLowerCase();
  if (norm === "groq") return "Groq";
  if (norm === "gemini") return "Google Gemini";
  return norm.toUpperCase();
}

export function getFallbackModelsForProvider(provider?: string | null): string[] {
  const norm = (provider || "gemini").trim().toLowerCase();
  return DEFAULT_FALLBACK_MODELS[norm] ?? DEFAULT_FALLBACK_MODELS.gemini;
}

/**
 * Resolve an active, configured provider and matching model given backend readiness
 * metadata and optional saved browser preferences. Never activates an unconfigured provider.
 */
export function resolveSelectedProviderAndModel(
  providers: LLMProviderStatusItem[],
  saved?: SavedRagSettings | null
): { provider: string; model: string } {
  const configuredProviders = providers.filter((p) => p.configured);
  const defaultProvider =
    configuredProviders.find((p) => p.is_default) ||
    configuredProviders[0] ||
    providers.find((p) => p.is_default) ||
    providers[0];

  const savedProvNorm = saved?.provider?.trim().toLowerCase();
  const matchedSaved = savedProvNorm
    ? configuredProviders.find((p) => p.provider.toLowerCase() === savedProvNorm)
    : undefined;

  const activeEntry = matchedSaved || defaultProvider;
  const activeProv = activeEntry ? activeEntry.provider.toLowerCase() : "gemini";
  const allowedModels = activeEntry?.models?.map((m) => m.model_name) || [];

  const savedModel = saved?.model?.trim();
  const isModelValidForProvider =
    Boolean(savedModel) &&
    (allowedModels.length > 0
      ? allowedModels.includes(savedModel!)
      : getFallbackModelsForProvider(activeProv).includes(savedModel!));

  const resolvedModel = isModelValidForProvider
    ? savedModel!
    : activeEntry?.default_model || getFallbackModelsForProvider(activeProv)[0];

  return {
    provider: activeProv,
    model: resolvedModel,
  };
}

/**
 * Format streaming SSE errors cleanly without assuming Gemini is the only provider.
 */
export function formatStreamErrorMessage(
  provider: string,
  rawErr: string
): { isQuota: boolean; message: string; inlineContent: string } {
  const displayName = formatProviderDisplayName(provider);
  const cleaned = rawErr.replace(/^LLM Streaming generation failed:\s*/i, "").trim();
  const lowered = cleaned.toLowerCase();
  const isQuota =
    lowered.includes("usage limit reached") ||
    lowered.includes("rate limit") ||
    lowered.includes("quota") ||
    lowered.includes("resource_exhausted") ||
    lowered.includes("429");

  if (isQuota) {
    const quotaMsg = `${displayName} usage or rate limit reached. Your retrieved sources are available, but a new AI response cannot be generated right now. Please try again shortly.`;
    return {
      isQuota: true,
      message: quotaMsg,
      inlineContent: quotaMsg,
    };
  }

  return {
    isQuota: false,
    message: cleaned || `${displayName} generation failed.`,
    inlineContent: `⚠️ **${displayName} Generation Error:** ${cleaned}`,
  };
}
