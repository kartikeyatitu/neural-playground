/**
 * The Prompt Studio's streaming client (M5). It reads POST /api/llm/generate's Server-Sent Events
 * with `fetch` and a stream reader, not with EventSource: EventSource can only send GET requests
 * without a body or headers, and it reconnects on its own, which for a billed generation would mean
 * a second paid request.
 *
 * Layers, each tested on its own:
 * 1. bytes → text: a streaming TextDecoder, so a UTF-8 character split across chunks is decoded once
 *    whole;
 * 2. text → SSE messages: the pure parser in lib/llm/sse.ts, which accepts any chunk boundary;
 * 3. messages → contract events: parseLlmStreamEvent checks every field, because the body is
 *    untrusted input;
 * 4. events → outcome: createStreamProtocol enforces the order (start, deltas, one terminal event).
 */
import type { LlmStreamEvent } from "../llm/contract";
import { createSseParser, type SseMessage } from "../llm/sse";
import { errorOf, outcomeOfErrorResponse, responseOf, type Fetch, type RemoteOutcome } from "./transport";

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

// #region stream-events
/**
 * One SSE message as a contract event, or null when it is not a valid one: the event name must
 * match the JSON `type`, and every field must have its contract type. Unknown event names are null.
 */
export function parseLlmStreamEvent(message: SseMessage): LlmStreamEvent | null {
  let value: unknown;
  try {
    value = JSON.parse(message.data);
  } catch {
    return null;
  }
  if (!isRecord(value) || value.type !== message.event) return null;
  switch (value.type) {
    case "start":
      return typeof value.model === "string" && typeof value.requestId === "string" && value.requestId.length <= 200 ? { type: "start", model: value.model, requestId: value.requestId } : null;
    case "delta":
      return typeof value.text === "string" ? { type: "delta", text: value.text } : null;
    case "done": {
      const response = responseOf(value);
      return response ? { type: "done", response } : null;
    }
    case "error": {
      const error = errorOf(value);
      if (!error) return null;
      return { type: "error", error: { code: KNOWN_CODES.find((c) => c === error.code) ?? "internal", message: error.message, retryable: error.retryable, ...(error.fields.length > 0 ? { fields: error.fields } : {}) } };
    }
    default:
      return null;
  }
}

const KNOWN_CODES = ["invalid-request", "payload-too-large", "unsupported-media-type", "unauthenticated", "forbidden", "disabled", "rate-limited", "busy", "provider-rate-limited", "provider-rejected", "provider-unavailable", "invalid-provider-response", "timeout", "cancelled", "internal"] as const;

/** A streamed error event as a Studio outcome (no HTTP status exists after the stream has started). */
export function outcomeOfStreamError(event: Extract<LlmStreamEvent, { type: "error" }>): RemoteOutcome {
  const { code, message, retryable } = event.error;
  switch (code) {
    case "timeout":
      return { kind: "timed-out", message };
    case "cancelled":
      return { kind: "cancelled" };
    case "provider-rate-limited":
      return { kind: "rate-limited", message, retryAfterSeconds: null, source: "provider" };
    case "rate-limited":
    case "busy":
      return { kind: "rate-limited", message, retryAfterSeconds: null, source: "application" };
    case "provider-rejected":
    case "provider-unavailable":
    case "invalid-provider-response":
      return { kind: "provider-unavailable", message, retryable };
    case "unauthenticated":
      return { kind: "access-required", message };
    case "invalid-request":
    case "payload-too-large":
    case "unsupported-media-type":
    case "forbidden":
      return { kind: "rejected", message, fields: event.error.fields ?? [] };
    case "disabled":
    case "internal":
      return { kind: "unavailable", message };
  }
}
// #endregion

// #region stream-protocol
export type ProtocolStep =
  | { readonly kind: "started"; readonly requestId: string }
  | { readonly kind: "text"; readonly text: string }
  | { readonly kind: "terminal"; readonly event: Extract<LlmStreamEvent, { type: "done" | "error" }> }
  | { readonly kind: "violation"; readonly problem: string };

/**
 * The order rules of the stream protocol: exactly one `start` first, then any number of deltas,
 * then exactly one terminal event. After the terminal event (or a violation) nothing is accepted.
 * A `done` must carry exactly the text the deltas delivered.
 */
export function createStreamProtocol() {
  let state: "before-start" | "streaming" | "ended" = "before-start";
  let text = "";
  return {
    accept(event: LlmStreamEvent): ProtocolStep {
      if (state === "ended") return { kind: "violation", problem: "event after the end" };
      if (state === "before-start") {
        if (event.type !== "start") {
          state = "ended";
          return { kind: "violation", problem: "missing start" };
        }
        state = "streaming";
        return { kind: "started", requestId: event.requestId };
      }
      switch (event.type) {
        case "start":
          state = "ended";
          return { kind: "violation", problem: "repeated start" };
        case "delta":
          text += event.text;
          return { kind: "text", text: event.text };
        case "done":
          state = "ended";
          if (event.response.text !== text) return { kind: "violation", problem: "final text differs from the streamed text" };
          return { kind: "terminal", event };
        case "error":
          state = "ended";
          return { kind: "terminal", event };
      }
    },
    /** Whether a terminal event has been accepted (or the stream was rejected). */
    ended: () => state === "ended",
  };
}
// #endregion

// #region text-batcher
/**
 * Coalesces text deltas so React renders at most once per scheduled tick (an animation frame in the
 * browser), however many deltas arrive. `flush()` delivers anything still waiting at once; call it
 * before reporting the outcome, so the final state always holds every delta.
 */
export function createTextBatcher(deliver: (text: string) => void, schedule: (run: () => void) => () => void) {
  let waiting = "";
  let cancel: (() => void) | null = null;
  const flush = () => {
    if (cancel) cancel();
    cancel = null;
    if (waiting === "") return;
    const text = waiting;
    waiting = "";
    deliver(text);
  };
  return {
    push(text: string) {
      if (text === "") return;
      waiting += text;
      if (cancel === null) cancel = schedule(flush);
    },
    flush,
  };
}
// #endregion

// #region stream-request
export interface StreamCallbacks {
  /** The server accepted the stream (its `start` event). */
  readonly onStart?: (requestId: string) => void;
  /** Answer text in order; `atMs` is browser time since the request was sent. */
  readonly onText: (text: string, atMs: number) => void;
}

const INTERRUPTED = "The stream ended before the response was complete.";

/**
 * The JSON body, or "aborted" as soon as the signal aborts, even where fetch does not error the body
 * on abort (the read would otherwise wait for a body that never ends). A body already being read is
 * locked, so it cannot be cancelled from here; the read is left behind, and the outcome is not.
 */
function jsonUnlessAborted(r: Response, signal: AbortSignal): Promise<{ readonly aborted: true } | { readonly aborted: false; readonly json: unknown }> {
  return new Promise((resolve) => {
    const onAbort = () => resolve({ aborted: true });
    signal.addEventListener("abort", onAbort, { once: true });
    void r
      .json()
      .then(
        (json: unknown) => resolve({ aborted: false, json }),
        () => resolve({ aborted: false, json: null }),
      )
      .finally(() => signal.removeEventListener("abort", onAbort));
  });
}
const INVALID = "The server sent an invalid stream.";

/**
 * POST /api/llm/generate with `stream: true`. Errors before the stream starts are ordinary HTTP
 * answers, mapped exactly as for JSON requests. After `start`, the outcome comes from the terminal
 * event. A stream that breaks off or breaks the protocol is "interrupted", and the text already
 * delivered through onText stays with the run as a partial response. The reader is always released:
 * on abort, on a violation and at the end.
 */
export async function sendGenerateStream(body: Record<string, unknown>, fetchFn: Fetch, signal: AbortSignal, now: () => number, callbacks: StreamCallbacks): Promise<RemoteOutcome> {
  const started = now();
  let r: Response;
  try {
    r = await fetchFn("/api/llm/generate", { method: "POST", credentials: "same-origin", headers: { "content-type": "application/json", accept: "text/event-stream" }, body: JSON.stringify(body), signal });
  } catch {
    return signal.aborted ? { kind: "cancelled" } : { kind: "unavailable", message: "The server could not be reached." };
  }
  // An abort that landed after fetch resolved, before this line, fired no listener (none was attached
  // yet, and a listener added to an aborted signal never fires): check the signal itself and release
  // the body. From here to the listener below the code is synchronous, so no abort can slip in between.
  if (signal.aborted) {
    void r.body?.cancel().catch(() => undefined);
    return { kind: "cancelled" };
  }
  const isStream = (r.headers.get("content-type") ?? "").toLowerCase().startsWith("text/event-stream");
  if (!r.ok || !isStream || r.body === null) {
    const read = await jsonUnlessAborted(r, signal);
    if (read.aborted || signal.aborted) return { kind: "cancelled" };
    const json = read.json;
    if (r.ok) {
      // A JSON success for a streaming request is not part of the protocol.
      const response = responseOf(json);
      return response ? { kind: "completed", response, clientMs: Math.round(now() - started) } : { kind: "interrupted", message: INVALID };
    }
    return outcomeOfErrorResponse(r, json);
  }

  const reader = r.body.getReader();
  const decoder = new TextDecoder("utf-8");
  const parser = createSseParser();
  const protocol = createStreamProtocol();
  let released = false;
  const release = () => {
    if (released) return;
    released = true;
    void reader.cancel().catch(() => undefined);
  };
  // Cancel works even where fetch does not error the body on abort: the read ends, the reader is released.
  signal.addEventListener("abort", release, { once: true });
  /** One SSE message: undefined to keep reading, or the run's outcome. */
  const consume = (message: SseMessage): RemoteOutcome | undefined => {
    const event = parseLlmStreamEvent(message);
    if (event === null) return message.event === "start" || message.event === "delta" || message.event === "done" || message.event === "error" ? { kind: "interrupted", message: INVALID } : undefined;
    const step = protocol.accept(event);
    switch (step.kind) {
      case "started":
        callbacks.onStart?.(step.requestId);
        return undefined;
      case "text":
        if (step.text !== "") callbacks.onText(step.text, Math.round(now() - started));
        return undefined;
      case "violation":
        return { kind: "interrupted", message: INVALID };
      case "terminal":
        return step.event.type === "done" ? { kind: "completed", response: step.event.response, clientMs: Math.round(now() - started) } : outcomeOfStreamError(step.event);
    }
  };
  try {
    for (;;) {
      const { value, done } = await reader.read();
      // stream: true keeps an incomplete UTF-8 sequence for the next chunk; the final call flushes it.
      const text = done ? decoder.decode() : decoder.decode(value, { stream: true });
      let messages: SseMessage[];
      try {
        messages = parser.push(text);
      } catch {
        release();
        return { kind: "interrupted", message: INVALID };
      }
      for (const message of messages) {
        const outcome = consume(message);
        if (outcome !== undefined) {
          release();
          return outcome;
        }
      }
      if (done) {
        released = true;
        parser.end();
        return signal.aborted ? { kind: "cancelled" } : { kind: "interrupted", message: INTERRUPTED };
      }
    }
  } catch {
    release();
    return signal.aborted ? { kind: "cancelled" } : { kind: "interrupted", message: INTERRUPTED };
  } finally {
    signal.removeEventListener("abort", release);
  }
}
// #endregion
