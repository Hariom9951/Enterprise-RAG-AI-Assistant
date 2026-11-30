import test from "node:test";
import assert from "node:assert/strict";
import {
  buildTraceJsonString,
  extractAgentEvidenceItems,
  formatSafeParametersSummary,
  formatTimelineToolEntry,
  summarizeAgentRunStatus,
} from "../src/lib/agentUi.ts";

test("GitHub routing result populates evidence chunks count, timeline tool_id, mock badge, and Trace JSON consistency", () => {
  const mockedResponse = {
    run_id: "run-gh-001",
    question: "Search my connected GitHub account for AI repositories.",
    final_answer: "Found enterprise RAG repo [1].",
    tool_calls: [
      {
        tool_id: "github_search",
        tool_name: "GitHub Repository & Issue Search",
        parameters: { query: "AI", search_type: "repositories", account_only: true },
        success: true,
        latency_ms: 42,
        retries: 0,
        error: null,
        result_summary: "1 result(s)",
        execution_mode: "mock",
      },
    ],
    total_tool_calls: 1,
    total_latency_ms: 55,
    prompt_tokens: 120,
    completion_tokens: 24,
    provider: "gemini",
    model_name: "gemini-3.5-flash",
    success: true,
    error_message: null,
    retrieved_documents: [
      {
        chunk_id: "github:repo:101",
        document_id: "github:repo:101",
        document_title: "GitHub Repo: devuser/nexus-rag",
        page_number: null,
        section_title: "External (github)",
        text: "[Repository: devuser/nexus-rag] Enterprise RAG platform",
        score: 1.0,
        provider: "github",
        source_url: "https://github.com/devuser/nexus-rag",
      },
    ],
  };

  const evidence = extractAgentEvidenceItems(mockedResponse);
  assert.equal(evidence.length, 1);
  assert.equal(evidence[0].provider, "github");
  assert.equal(evidence[0].source_url, "https://github.com/devuser/nexus-rag");

  const timeline = formatTimelineToolEntry(mockedResponse.tool_calls[0]);
  assert.equal(timeline.toolId, "github_search");
  assert.equal(timeline.statusLabel, "success");
  assert.equal(timeline.executionMode, "mock");
  assert.match(timeline.parametersSummary ?? "", /query: "AI"/);
  assert.match(timeline.parametersSummary ?? "", /search_type: "repositories"/);

  const summary = summarizeAgentRunStatus(mockedResponse);
  assert.equal(summary.statusKind, "success");
  assert.match(summary.bannerText, /GitHub Search operation completed cleanly/);
  assert.equal(summary.toolCallCount, 1);
  assert.equal(summary.evidenceCount, 1);
  assert.equal(summary.isEmptyResults, false);
  assert.equal(summary.traceConsistent, true);

  const traceParsed = JSON.parse(buildTraceJsonString(mockedResponse));
  assert.equal(traceParsed.total_tool_calls, traceParsed.tool_calls.length);
  assert.equal(traceParsed.tool_calls[0].tool_id, "github_search");
});

test("Failed GitHub run renders failed timeline entry, honest error banner, and empty chunks", () => {
  const failedResponse = {
    run_id: "run-gh-err",
    question: "Search my GitHub repositories.",
    final_answer:
      "GitHub is not connected or your GitHub authorization is inactive.",
    tool_calls: [
      {
        tool_id: "github_search",
        tool_name: "GitHub Repository & Issue Search",
        parameters: { query: "repositories", search_type: "repositories" },
        success: false,
        latency_ms: 8,
        retries: 0,
        error: "[github] No github connection found for this user.",
        result_summary: null,
      },
    ],
    total_tool_calls: 1,
    total_latency_ms: 12,
    prompt_tokens: 0,
    completion_tokens: 0,
    provider: "gemini",
    model_name: "gemini-3.5-flash",
    success: false,
    error_message: "[github] No github connection found for this user.",
    retrieved_documents: [],
  };

  const timeline = formatTimelineToolEntry(failedResponse.tool_calls[0]);
  assert.equal(timeline.toolId, "github_search");
  assert.equal(timeline.statusLabel, "failed");
  assert.match(timeline.error ?? "", /No github connection/);

  const summary = summarizeAgentRunStatus(failedResponse);
  assert.equal(summary.statusKind, "failed");
  assert.match(summary.bannerText, /No github connection/);
  assert.equal(summary.evidenceCount, 0);
  assert.equal(summary.isEmptyResults, true);
  assert.equal(summary.traceConsistent, true);
});

test("Empty results state and unsafe source_url rejection work cleanly", () => {
  const emptyWithBadUrl = {
    run_id: "run-empty",
    question: "Search my GitHub",
    final_answer: "No matching repos found.",
    tool_calls: [
      {
        tool_id: "semantic_search",
        tool_name: "Semantic Document Search",
        parameters: { query: "test" },
        success: true,
        latency_ms: 15,
        retries: 0,
        error: null,
        result_summary: "0 result(s)",
      },
    ],
    total_tool_calls: 1,
    total_latency_ms: 20,
    prompt_tokens: 10,
    completion_tokens: 5,
    provider: "groq",
    model_name: "qwen/qwen3.8-27b",
    success: true,
    error_message: null,
    retrieved_documents: [
      {
        chunk_id: "c1",
        document_id: "d1",
        document_name: "Doc",
        text: "Chunk body",
        score: 0.7,
        provider: "internal_rag",
        source_url: "javascript:alert(1)",
      },
    ],
  };

  const evidence = extractAgentEvidenceItems(emptyWithBadUrl);
  assert.equal(evidence.length, 1);
  assert.equal(evidence[0].source_url, null);

  const nullEvidence = extractAgentEvidenceItems(null);
  assert.deepEqual(nullEvidence, []);

  const redacted = formatSafeParametersSummary({
    query: "FastAPI",
    access_token: "gho_secret_token",
    authorization: "Bearer xyz",
  });
  assert.match(redacted ?? "", /query: "FastAPI"/);
  assert.match(redacted ?? "", /access_token: \[REDACTED\]/);
  assert.doesNotMatch(redacted ?? "", /gho_secret_token/);
});

test("UI summary accurately reflects transient retry recovery state", () => {
  const retriedResponse = {
    run_id: "run-retry",
    question: "Define microorganisms",
    final_answer: "Microorganisms are microscopic organisms [1].",
    tool_calls: [
      {
        tool_id: "semantic_search",
        tool_name: "Semantic Document Search",
        parameters: { query: "microorganisms" },
        success: true,
        latency_ms: 110,
        retries: 2,
        error: null,
        result_summary: "1 result(s)",
      },
    ],
    total_tool_calls: 1,
    total_latency_ms: 140,
    prompt_tokens: 40,
    completion_tokens: 15,
    provider: "groq",
    model_name: "qwen/qwen3.8-27b",
    success: true,
    error_message: null,
    retrieved_documents: [],
  };

  const summary = summarizeAgentRunStatus(retriedResponse);
  assert.equal(summary.statusKind, "success");
  assert.equal(summary.totalRetries, 2);
  assert.match(summary.bannerText, /2 transient retries recovered/);
});
