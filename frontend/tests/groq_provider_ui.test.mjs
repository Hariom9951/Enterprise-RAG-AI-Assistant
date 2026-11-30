import test from "node:test";
import assert from "node:assert/strict";
import {
  formatProviderDisplayName,
  formatStreamErrorMessage,
  resolveSelectedProviderAndModel,
} from "../src/lib/llmConfig.ts";

const PROVIDERS_ONLY_GEMINI = [
  {
    provider: "gemini",
    display_name: "Google Gemini",
    configured: true,
    is_default: true,
    default_model: "gemini-3.5-flash",
    supports_streaming: true,
    supports_tool_calling: true,
    models: [
      {
        model_name: "gemini-3.5-flash",
        supports_streaming: true,
        supports_tool_calling: true,
      },
    ],
  },
  {
    provider: "groq",
    display_name: "Groq",
    configured: false,
    is_default: false,
    default_model: "llama-3.3-70b-versatile",
    supports_streaming: true,
    supports_tool_calling: true,
    models: [
      {
        model_name: "llama-3.3-70b-versatile",
        supports_streaming: true,
        supports_tool_calling: true,
      },
      {
        model_name: "llama-3.1-8b-instant",
        supports_streaming: true,
        supports_tool_calling: true,
      },
    ],
  },
];

const PROVIDERS_BOTH_CONFIGURED = PROVIDERS_ONLY_GEMINI.map((p) =>
  p.provider === "groq" ? { ...p, configured: true } : p
);

test("Default provider selection preserves Google Gemini even when Groq is configured", () => {
  const res = resolveSelectedProviderAndModel(PROVIDERS_BOTH_CONFIGURED, null);
  assert.equal(res.provider, "gemini");
  assert.equal(res.model, "gemini-3.5-flash");
});

test("Unconfigured Groq cannot be activated from saved preferences", () => {
  const res = resolveSelectedProviderAndModel(PROVIDERS_ONLY_GEMINI, {
    provider: "groq",
    model: "llama-3.3-70b-versatile",
  });
  assert.equal(res.provider, "gemini");
  assert.equal(res.model, "gemini-3.5-flash");
});

test("Configured Groq allows selecting Groq and valid Groq models", () => {
  const resDefaultGroq = resolveSelectedProviderAndModel(PROVIDERS_BOTH_CONFIGURED, {
    provider: "groq",
  });
  assert.equal(resDefaultGroq.provider, "groq");
  assert.equal(resDefaultGroq.model, "llama-3.3-70b-versatile");

  const resInstant = resolveSelectedProviderAndModel(PROVIDERS_BOTH_CONFIGURED, {
    provider: "groq",
    model: "llama-3.1-8b-instant",
  });
  assert.equal(resInstant.provider, "groq");
  assert.equal(resInstant.model, "llama-3.1-8b-instant");

  // Cross-provider mismatched saved model resets safely to Groq default model
  const resMismatched = resolveSelectedProviderAndModel(PROVIDERS_BOTH_CONFIGURED, {
    provider: "groq",
    model: "gemini-3.5-flash",
  });
  assert.equal(resMismatched.provider, "groq");
  assert.equal(resMismatched.model, "llama-3.3-70b-versatile");
});

test("Provider display formatting and streaming error messages reflect active provider", () => {
  assert.equal(formatProviderDisplayName("groq"), "Groq");
  assert.equal(formatProviderDisplayName("gemini"), "Google Gemini");

  const groqQuota = formatStreamErrorMessage(
    "groq",
    "Groq usage or rate limit reached (429)."
  );
  assert.equal(groqQuota.isQuota, true);
  assert.match(groqQuota.message, /^Groq usage or rate limit reached/);

  const groqErr = formatStreamErrorMessage(
    "groq",
    "LLM Streaming generation failed: Groq API Key is not configured."
  );
  assert.equal(groqErr.isQuota, false);
  assert.match(groqErr.inlineContent, /\*\*Groq Generation Error:\*\*/);
});
