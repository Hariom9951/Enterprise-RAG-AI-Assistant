import test from "node:test";
import assert from "node:assert/strict";
import {
  buildOAuthRedirectTarget,
  deriveProviderConnectionState,
  formatOAuthProviderLabel,
  isSafeProviderAuthorizeUrl,
} from "../src/lib/oauthUi.ts";
import {
  extractAgentEvidenceItems,
  formatTimelineToolEntry,
  summarizeAgentRunStatus,
} from "../src/lib/agentUi.ts";

test("deriveProviderConnectionState tracks Google Drive lifecycle independently of GitHub", () => {
  assert.equal(
    deriveProviderConnectionState({
      provider: "google_drive",
      connection: null,
      connectingProvider: null,
      disconnectingProvider: null,
      failedProvider: null,
    }),
    "not_connected"
  );

  assert.equal(
    deriveProviderConnectionState({
      provider: "google_drive",
      connection: null,
      connectingProvider: "google_drive",
      disconnectingProvider: null,
      failedProvider: null,
    }),
    "connecting"
  );

  assert.equal(
    deriveProviderConnectionState({
      provider: "google_drive",
      connection: { provider: "google_drive", connection_status: "connected" },
      connectingProvider: "github",
      disconnectingProvider: null,
      failedProvider: "github",
    }),
    "connected"
  );

  assert.equal(
    deriveProviderConnectionState({
      provider: "google_drive",
      connection: { provider: "google_drive", connection_status: "expired" },
      connectingProvider: null,
      disconnectingProvider: null,
      failedProvider: null,
    }),
    "expired"
  );

  assert.equal(
    deriveProviderConnectionState({
      provider: "google_drive",
      connection: null,
      connectingProvider: null,
      disconnectingProvider: null,
      failedProvider: "google_drive",
    }),
    "connection_failed"
  );

  assert.equal(
    deriveProviderConnectionState({
      provider: "google_drive",
      connection: { provider: "google_drive", connection_status: "connected" },
      connectingProvider: null,
      disconnectingProvider: "google_drive",
      failedProvider: null,
    }),
    "disconnecting"
  );
});

test("isSafeProviderAuthorizeUrl permits only valid Google OAuth URLs for google_drive", () => {
  assert.equal(
    isSafeProviderAuthorizeUrl(
      "google_drive",
      "https://accounts.google.com/o/oauth2/v2/auth?client_id=123&scope=drive.readonly"
    ),
    true
  );
  assert.equal(
    isSafeProviderAuthorizeUrl(
      "google_drive",
      "http://accounts.google.com/o/oauth2/v2/auth"
    ),
    false
  );
  assert.equal(
    isSafeProviderAuthorizeUrl(
      "google_drive",
      "https://evil.example.com/o/oauth2/v2/auth"
    ),
    false
  );
  assert.equal(
    isSafeProviderAuthorizeUrl(
      "google_drive",
      "https://github.com/login/oauth/authorize"
    ),
    false
  );
  assert.equal(formatOAuthProviderLabel("google_drive"), "Google Drive");
  assert.equal(
    buildOAuthRedirectTarget("https://app.nexusai.example.com/"),
    "https://app.nexusai.example.com/settings"
  );
});

test("Agent UI helpers render Google Drive success, empty, and failed states accurately", () => {
  const successRun = {
    run_id: "run-gd-001",
    question: "Find my resume in Google Drive.",
    final_answer: "Found Resume_2026.gdoc [1].",
    tool_calls: [
      {
        tool_id: "google_drive_search",
        tool_name: "Google Drive Search",
        parameters: { query: "resume", max_results: 5 },
        success: true,
        latency_ms: 85,
        retries: 0,
        error: null,
        result_summary: "1 result(s)",
        execution_mode: "mock",
      },
    ],
    total_tool_calls: 1,
    total_latency_ms: 210,
    prompt_tokens: 40,
    completion_tokens: 15,
    retrieved_documents: [
      {
        chunk_id: "res-001",
        document_id: "res-001",
        document_title: "Resume_2026.gdoc",
        page_number: null,
        section_title: "External (google_drive)",
        text: "Projects: NexusAI Enterprise RAG Assistant",
        score: 1.0,
        provider: "google_drive",
        source_url: "https://docs.google.com/document/d/res-001/edit",
        metadata: {
          mime_type: "application/vnd.google-apps.document",
          modified_time: "2026-11-30T08:00:00Z",
        },
      },
    ],
    confidence_score: 1.0,
    citations: [],
    success: true,
    error_message: null,
  };

  const items = extractAgentEvidenceItems(successRun);
  assert.equal(items.length, 1);
  assert.equal(items[0].provider, "google_drive");
  assert.equal(items[0].metadata?.mime_type, "application/vnd.google-apps.document");
  assert.equal(
    items[0].source_url,
    "https://docs.google.com/document/d/res-001/edit"
  );

  const summaryOk = summarizeAgentRunStatus(successRun);
  assert.equal(summaryOk.statusKind, "success");
  assert.match(summaryOk.bannerText, /Google Drive Search completed cleanly \(1 file\(s\) retrieved\)/);

  const emptyRun = {
    ...successRun,
    tool_calls: [{ ...successRun.tool_calls[0], result_summary: "0 result(s)" }],
    retrieved_documents: [],
  };
  assert.equal(formatTimelineToolEntry(emptyRun.tool_calls[0]).statusLabel, "empty");
  assert.match(
    summarizeAgentRunStatus(emptyRun).bannerText,
    /no matching Google Drive files were found/
  );

  const failedRun = {
    ...successRun,
    tool_calls: [
      {
        ...successRun.tool_calls[0],
        success: false,
        error: "[google_drive] Authorization failed (HTTP 401).",
        result_summary: null,
      },
    ],
    retrieved_documents: [],
    success: false,
    error_message: "[google_drive] Authorization failed (HTTP 401).",
  };
  assert.equal(formatTimelineToolEntry(failedRun.tool_calls[0]).statusLabel, "failed");
  const summaryFail = summarizeAgentRunStatus(failedRun);
  assert.equal(summaryFail.statusKind, "failed");
  assert.match(summaryFail.bannerText, /401/);
});
