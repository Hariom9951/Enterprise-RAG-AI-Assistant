import test from "node:test";
import assert from "node:assert/strict";
import {
  classifyStreamCatchError,
  extractHttpErrorMessage,
  parseSseFrames,
} from "../src/lib/chatStream.ts";
import {
  formatProviderDisplayName,
  formatStreamErrorMessage,
} from "../src/lib/llmConfig.ts";

test("parseSseFrames handles split TCP chunks, CRLF newlines, and EOF flush", () => {
  const chunk1 = "event: citations\r\ndata: [{\"citation_index\":1}]\r\n\r\nevent: tok";
  const step1 = parseSseFrames(chunk1, false);
  assert.equal(step1.events.length, 1);
  assert.equal(step1.events[0].event, "citations");
  assert.equal(step1.events[0].data, '[{"citation_index":1}]');
  assert.equal(step1.rest, "event: tok");

  const chunk2 = step1.rest + 'en\r\ndata: "Hello "\r\n\r\nevent: token\r\ndata: "World"';
  const step2 = parseSseFrames(chunk2, false);
  assert.equal(step2.events.length, 1);
  assert.equal(step2.events[0].event, "token");
  assert.equal(step2.events[0].data, '"Hello "');

  const finalStep = parseSseFrames(step2.rest, true);
  assert.equal(finalStep.events.length, 1);
  assert.equal(finalStep.events[0].event, "token");
  assert.equal(finalStep.events[0].data, '"World"');
  assert.equal(finalStep.rest, "");
});

test("parseSseFrames ignores comments and joins multi-line data safely", () => {
  const raw = [
    ": heartbeat keepalive",
    "",
    "event: error",
    "data: Groq API authentication failed.",
    "data: Please verify GROQ_API_KEY.",
    "",
    "",
  ].join("\n");

  const { events } = parseSseFrames(raw, false);
  assert.equal(events.length, 1);
  assert.equal(events[0].event, "error");
  assert.equal(
    events[0].data,
    "Groq API authentication failed.\nPlease verify GROQ_API_KEY."
  );
});

test("extractHttpErrorMessage preserves FastAPI detail and validation messages", () => {
  assert.equal(
    extractHttpErrorMessage(
      404,
      "Not Found",
      JSON.stringify({ detail: "Conversation session not found or unauthorized." })
    ),
    "Conversation session not found or unauthorized."
  );

  assert.equal(
    extractHttpErrorMessage(
      422,
      "Unprocessable Entity",
      JSON.stringify({ detail: [{ msg: "Input should be at least 1 character" }] })
    ),
    "Input should be at least 1 character"
  );

  assert.equal(
    extractHttpErrorMessage(502, "Bad Gateway", ""),
    "Connection failed (502 Bad Gateway)"
  );
});

test("classifyStreamCatchError handles AbortError, transport drops, and real errors accurately", () => {
  const abortErr = new Error("The user aborted a request.");
  abortErr.name = "AbortError";
  const aborted = classifyStreamCatchError(abortErr, "Groq");
  assert.equal(aborted.aborted, true);
  assert.equal(aborted.isTransportDrop, false);

  const drop = classifyStreamCatchError(new TypeError("network error"), "Groq");
  assert.equal(drop.aborted, false);
  assert.equal(drop.isTransportDrop, true);
  assert.equal(drop.rawMessage, "network error");

  const modelErr = classifyStreamCatchError(
    new Error("Selected model is unavailable on Google Gemini."),
    "Google Gemini"
  );
  assert.equal(modelErr.aborted, false);
  assert.equal(modelErr.isTransportDrop, false);
  assert.equal(
    modelErr.rawMessage,
    "Selected model is unavailable on Google Gemini."
  );
});

test("formatStreamErrorMessage formats Groq and Gemini auth vs quota errors without cross-contamination", () => {
  const groqAuth = formatStreamErrorMessage(
    "groq",
    "Groq API authentication failed. Please verify GROQ_API_KEY on the server."
  );
  assert.equal(groqAuth.isQuota, false);
  assert.match(groqAuth.inlineContent, /Groq Generation Error/);
  assert.doesNotMatch(groqAuth.inlineContent, /Gemini/);

  const geminiQuota = formatStreamErrorMessage("gemini", "HTTP 429 RESOURCE_EXHAUSTED");
  assert.equal(geminiQuota.isQuota, true);
  assert.match(geminiQuota.message, /Google Gemini usage or rate limit reached/);
  assert.equal(formatProviderDisplayName("groq"), "Groq");
  assert.equal(formatProviderDisplayName("gemini"), "Google Gemini");
});
