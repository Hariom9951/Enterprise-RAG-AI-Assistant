/**
 * Enterprise RAG AI Assistant — Agent UI View-Model Helpers
 * ==========================================================
 * Pure deterministic helpers for rendering Agent execution results,
 * timeline tool names/statuses, retrieved evidence chunks, and trace JSON consistency.
 */

import type { AgentChatResponse, AgentToolCallResponse } from "./agentApi";

export interface AgentEvidenceItem {
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number | null;
  section_title: string | null;
  text: string;
  score: number;
  provider: string;
  source_url: string | null;
  metadata?: Record<string, unknown>;
}

export interface TimelineToolEntry {
  toolId: string;
  toolName: string;
  statusLabel: "success" | "empty" | "failed";
  executionMode: string | null;
  parametersSummary: string | null;
  latencyMs: number;
  retries: number;
  error: string | null;
  resultSummary: string | null;
}

const SENSITIVE_KEY_MARKERS = [
  "token",
  "secret",
  "password",
  "authorization",
  "api_key",
  "credential",
  "cookie",
];

/**
 * Format safe tool parameters for display in Timeline without ever exposing tokens or secrets.
 */
export function formatSafeParametersSummary(
  params: Record<string, unknown> | null | undefined
): string | null {
  if (!params || typeof params !== "object") return null;
  const parts: string[] = [];
  for (const [key, val] of Object.entries(params)) {
    const low = key.toLowerCase();
    if (SENSITIVE_KEY_MARKERS.some((marker) => low.includes(marker))) {
      parts.push(`${key}: [REDACTED]`);
      continue;
    }
    if (val === undefined || val === null || val === "") continue;
    const text = typeof val === "string" ? `"${val.slice(0, 60)}"` : String(val);
    parts.push(`${key}: ${text}`);
  }
  return parts.length > 0 ? parts.join(" · ") : null;
}

export interface AgentRunStatusSummary {
  statusKind: "success" | "partial_failure" | "failed";
  bannerText: string;
  toolCallCount: number;
  totalRetries: number;
  evidenceCount: number;
  isEmptyResults: boolean;
  traceConsistent: boolean;
}

function normalizeSafeHttpsUrl(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.startsWith("//")) return null;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === "https:" ? parsed.toString() : null;
  } catch {
    return null;
  }
}

/**
 * Extract normalized retrieved evidence items (document chunks or GitHub/connector items)
 * from an AgentChatResponse so the Chunks/Evidence panel never hardcodes 0.
 */
export function extractAgentEvidenceItems(
  result: AgentChatResponse | null
): AgentEvidenceItem[] {
  if (!result || !Array.isArray(result.retrieved_documents)) {
    return [];
  }

  const items: AgentEvidenceItem[] = [];
  for (const raw of result.retrieved_documents) {
    if (!raw || typeof raw !== "object") continue;
    const rec = raw as Record<string, unknown>;
    const rawPage = rec.page_number;
    const rawScore = rec.score;

    items.push({
      chunk_id: String(rec.chunk_id ?? rec.id ?? ""),
      document_id: String(rec.document_id ?? ""),
      document_name: String(
        rec.document_title ?? rec.document_name ?? "Untitled Source"
      ),
      page_number: typeof rawPage === "number" ? rawPage : null,
      section_title:
        typeof rec.section_title === "string" ? rec.section_title : null,
      text: String(rec.text ?? ""),
      score: typeof rawScore === "number" ? rawScore : 1.0,
      provider: String(rec.provider ?? "internal_rag"),
      source_url: normalizeSafeHttpsUrl(rec.source_url),
      metadata:
        rec.metadata && typeof rec.metadata === "object"
          ? (rec.metadata as Record<string, unknown>)
          : undefined,
    });
  }
  return items;
}

/**
 * Format a single AgentToolCallResponse for timeline rendering so exact tool IDs
 * (e.g. `github_search`, `semantic_search`), failures, and mock/live badges are explicit.
 */
export function formatTimelineToolEntry(
  call: AgentToolCallResponse
): TimelineToolEntry {
  const isEmpty =
    call.success &&
    typeof call.result_summary === "string" &&
    call.result_summary.startsWith("0 result");
  return {
    toolId: call.tool_id,
    toolName: call.tool_name || call.tool_id,
    statusLabel: !call.success ? "failed" : isEmpty ? "empty" : "success",
    executionMode:
      typeof call.execution_mode === "string" && call.execution_mode.trim()
        ? call.execution_mode.trim()
        : null,
    parametersSummary: formatSafeParametersSummary(call.parameters),
    latencyMs: call.latency_ms,
    retries: call.retries,
    error: call.error ?? null,
    resultSummary: call.result_summary ?? null,
  };
}

/**
 * Summarize overall Agent execution status, trace consistency, and empty/error states.
 */
export function summarizeAgentRunStatus(
  result: AgentChatResponse
): AgentRunStatusSummary {
  const toolCalls = Array.isArray(result.tool_calls) ? result.tool_calls : [];
  const toolCallCount =
    typeof result.total_tool_calls === "number"
      ? result.total_tool_calls
      : toolCalls.length;
  const evidenceCount = extractAgentEvidenceItems(result).length;
  const hasFailedTool = toolCalls.some((t) => !t.success);
  const totalRetries = toolCalls.reduce((acc, t) => acc + (t.retries || 0), 0);
  const usedGitHub = toolCalls.some((t) => t.tool_id === "github_search");
  const usedDrive = toolCalls.some((t) => t.tool_id === "google_drive_search");
  const usedSemantic = toolCalls.some((t) => t.tool_id === "semantic_search");
  const traceConsistent =
    toolCallCount === toolCalls.length &&
    toolCalls.every((t) => typeof t.tool_id === "string" && t.tool_id.length > 0);

  if (!result.success) {
    return {
      statusKind: "failed",
      bannerText:
        result.error_message ||
        (usedDrive && !usedGitHub
          ? "Google Drive Search failed while contacting Google Drive."
          : usedGitHub
          ? "GitHub Search failed while contacting GitHub."
          : "Agent execution failed while contacting one or more required tools."),
      toolCallCount,
      totalRetries,
      evidenceCount,
      isEmptyResults: evidenceCount === 0,
      traceConsistent,
    };
  }

  if (hasFailedTool) {
    return {
      statusKind: "partial_failure",
      bannerText: `Completed with warnings across ${toolCallCount} tool operation(s); at least one tool call failed.`,
      toolCallCount,
      totalRetries,
      evidenceCount,
      isEmptyResults: evidenceCount === 0,
      traceConsistent,
    };
  }

  let bannerText = `Workflow completed successfully via ${toolCallCount} safe tool operation(s).`;
  if (usedDrive && !usedGitHub && !usedSemantic) {
    bannerText =
      evidenceCount === 0
        ? "Google Drive Search completed cleanly — no matching Google Drive files were found."
        : `Google Drive Search completed cleanly (${evidenceCount} file(s) retrieved).`;
  } else if (usedDrive && usedSemantic && !usedGitHub) {
    bannerText = `Google Drive Search and Semantic Document Search completed cleanly (${evidenceCount} total item(s)).`;
  } else if (usedDrive && usedGitHub) {
    bannerText = `Google Drive Search and GitHub Search completed cleanly (${evidenceCount} total item(s)).`;
  } else if (usedGitHub && !usedSemantic) {
    bannerText =
      evidenceCount === 0
        ? "GitHub Search completed cleanly — no matching GitHub repositories or issues were found."
        : `GitHub Search operation completed cleanly (${evidenceCount} item(s) retrieved).`;
  } else if (usedGitHub && usedSemantic) {
    bannerText = `GitHub Search and Semantic Document Search completed cleanly (${evidenceCount} total item(s)).`;
  }
  if (totalRetries > 0) {
    bannerText = `${bannerText} (${totalRetries} transient ${totalRetries === 1 ? "retry" : "retries"} recovered)`;
  }

  return {
    statusKind: "success",
    bannerText,
    toolCallCount,
    totalRetries,
    evidenceCount,
    isEmptyResults: evidenceCount === 0,
    traceConsistent,
  };
}

/**
 * Serialize consistent Trace JSON payload for inspector view & tests.
 */
export function buildTraceJsonString(result: AgentChatResponse): string {
  return JSON.stringify(result, null, 2);
}
