export interface ParsedSseEvent {
  event: string;
  data: string;
}

/**
 * Parse complete SSE frames from a buffered chunk stream.
 * Supports LF and CRLF line endings, multi-line `data:` payloads, and EOF flush.
 */
export function parseSseFrames(
  buffer: string,
  flush: boolean = false
): { events: ParsedSseEvent[]; rest: string } {
  const normalized = buffer.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  const rawFrames = normalized.split("\n\n");
  const rest = flush ? "" : (rawFrames.pop() ?? "");
  const events: ParsedSseEvent[] = [];

  for (const frame of rawFrames) {
    if (!frame.trim()) continue;
    const lines = frame.split("\n");
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        const parsedEvent = line.slice(6).trim();
        if (parsedEvent) {
          eventName = parsedEvent;
        }
      } else if (line.startsWith("data:")) {
        const rawValue = line.slice(5);
        dataLines.push(rawValue.startsWith(" ") ? rawValue.slice(1) : rawValue);
      }
    }

    if (dataLines.length > 0) {
      events.push({
        event: eventName,
        data: dataLines.join("\n"),
      });
    }
  }

  return { events, rest };
}

/**
 * Extract a user-facing error message from an HTTP error response body.
 */
export function extractHttpErrorMessage(
  status: number,
  statusText: string,
  rawBody: string
): string {
  const fallback = `Connection failed (${status}${statusText ? ` ${statusText}` : ""})`;
  const trimmed = rawBody.trim();
  if (!trimmed) return fallback;

  try {
    const parsed = JSON.parse(trimmed) as {
      detail?: unknown;
      message?: unknown;
      error?: unknown;
    };
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      return parsed.detail.trim();
    }
    if (Array.isArray(parsed.detail) && parsed.detail.length > 0) {
      const firstMsg = parsed.detail
        .map((item) =>
          item && typeof item === "object" && "msg" in item
            ? String((item as { msg?: unknown }).msg ?? "")
            : ""
        )
        .filter(Boolean)
        .join("; ");
      if (firstMsg) return firstMsg;
    }
    if (typeof parsed.message === "string" && parsed.message.trim()) {
      return parsed.message.trim();
    }
    if (typeof parsed.error === "string" && parsed.error.trim()) {
      return parsed.error.trim();
    }
  } catch {
    // Plain-text error payload
  }

  return trimmed.slice(0, 300);
}

/**
 * Classify a caught SSE fetch/reader error without masking root causes behind streamed text.
 */
export function classifyStreamCatchError(
  err: unknown,
  providerDisplayName: string
): {
  aborted: boolean;
  isTransportDrop: boolean;
  rawMessage: string;
} {
  if (err instanceof Error && err.name === "AbortError") {
    return {
      aborted: true,
      isTransportDrop: false,
      rawMessage: "",
    };
  }

  const rawMessage =
    err instanceof Error && err.message.trim()
      ? err.message.trim()
      : `${providerDisplayName} stream was interrupted before completion.`;

  const lowered = rawMessage.toLowerCase();
  const isTransportDrop =
    lowered === "network error" ||
    lowered === "failed to fetch" ||
    lowered.includes("networkerror");

  return {
    aborted: false,
    isTransportDrop,
    rawMessage,
  };
}
