/**
 * The Prompt Studio's HTTP client for the model API. `fetch` is injected, so every server answer is
 * mapped to a Studio outcome in plain unit tests. Runs in the browser: it never sees a secret (the
 * session is an HttpOnly cookie the browser attaches by itself) and imports nothing server-only.
 */
import type { LlmFieldError, LlmResponse, LlmStopReason } from "../llm/contract";

// #region studio-transport
export type Fetch = (input: string, init?: RequestInit) => Promise<Response>;

export interface ExecutionStatus {
  readonly executionAvailable: boolean;
  readonly signedIn: boolean;
}

/**
 * Outcomes of a request that left the browser (local validation outcomes live in studio-state).
 * Application limits and provider throttling are both "rate-limited", told apart by `source`.
 * "provider-unavailable" is the model service failing; "unavailable" is this server not executing.
 */
export type RemoteOutcome =
  | { readonly kind: "completed"; readonly response: LlmResponse; readonly clientMs: number }
  | { readonly kind: "access-required"; readonly message: string }
  | { readonly kind: "rejected"; readonly message: string; readonly fields: readonly LlmFieldError[] }
  | { readonly kind: "rate-limited"; readonly message: string; readonly retryAfterSeconds: number | null; readonly source: "application" | "provider" }
  | { readonly kind: "cancelled" }
  | { readonly kind: "timed-out"; readonly message: string }
  | { readonly kind: "provider-unavailable"; readonly message: string; readonly retryable: boolean }
  | { readonly kind: "unavailable"; readonly message: string };

const UNAVAILABLE = "Model execution is not available yet.";

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** The code, message, retry advice and field errors of an API error body, or null when the body is not one. */
function errorOf(body: unknown): { readonly code: string; readonly message: string; readonly retryable: boolean; readonly fields: readonly LlmFieldError[] } | null {
  if (!isRecord(body) || !isRecord(body.error)) return null;
  const { code, message, retryable, fields } = body.error;
  if (typeof code !== "string" || typeof message !== "string") return null;
  const list = Array.isArray(fields) ? fields.filter((f): f is LlmFieldError => isRecord(f) && typeof f.path === "string" && typeof f.message === "string") : [];
  return { code, message, retryable: retryable === true, fields: list };
}

const PROVIDER_CODES: readonly string[] = ["provider-rejected", "provider-unavailable", "invalid-provider-response"];

const STOP_REASONS: readonly LlmStopReason[] = ["end", "max-tokens", "refusal", "other"];
const countOrNull = (v: unknown) => (typeof v === "number" && Number.isSafeInteger(v) && v >= 0 ? v : null);

/** A completed response, checked field by field; anything malformed is treated as no response. */
function responseOf(body: unknown): LlmResponse | null {
  if (!isRecord(body) || !isRecord(body.response)) return null;
  const { model, text, stopReason, usage, timing, providerRequestId } = body.response;
  const stop = STOP_REASONS.find((s) => s === stopReason);
  if (typeof model !== "string" || typeof text !== "string" || !stop || !isRecord(usage) || !isRecord(timing)) return null;
  return {
    model,
    text,
    stopReason: stop,
    usage: { inputTokens: countOrNull(usage.inputTokens), outputTokens: countOrNull(usage.outputTokens), cacheReadInputTokens: countOrNull(usage.cacheReadInputTokens), cacheWriteInputTokens: countOrNull(usage.cacheWriteInputTokens) },
    timing: { totalMs: countOrNull(timing.totalMs), timeToFirstTokenMs: countOrNull(timing.timeToFirstTokenMs) },
    providerRequestId: typeof providerRequestId === "string" ? providerRequestId : null,
  };
}

/** GET /api/llm/session. Any failure means "not available": the Studio never assumes access. */
export async function fetchExecutionStatus(fetchFn: Fetch): Promise<ExecutionStatus> {
  try {
    const r = await fetchFn("/api/llm/session", { method: "GET", credentials: "same-origin", cache: "no-store" });
    const body: unknown = r.ok ? await r.json() : null;
    if (isRecord(body) && typeof body.executionAvailable === "boolean" && typeof body.signedIn === "boolean") return { executionAvailable: body.executionAvailable, signedIn: body.signedIn };
  } catch {
    // Offline or blocked: treat as unavailable.
  }
  return { executionAvailable: false, signedIn: false };
}

/** POST /api/llm/session with an access code. The code is sent once and never stored by the Studio. */
export async function signIn(code: string, fetchFn: Fetch): Promise<{ readonly ok: true } | { readonly ok: false; readonly message: string }> {
  try {
    const r = await fetchFn("/api/llm/session", { method: "POST", credentials: "same-origin", headers: { "content-type": "application/json" }, body: JSON.stringify({ code }) });
    if (r.ok) return { ok: true };
    return { ok: false, message: errorOf(await r.json().catch(() => null))?.message ?? "Sign-in failed." };
  } catch {
    return { ok: false, message: "The server could not be reached." };
  }
}

/** POST /api/llm/generate. Maps every status to an outcome; nothing here invents a response. */
export async function sendGenerate(body: Record<string, unknown>, fetchFn: Fetch, signal: AbortSignal, now: () => number): Promise<RemoteOutcome> {
  const started = now();
  let r: Response;
  try {
    r = await fetchFn("/api/llm/generate", { method: "POST", credentials: "same-origin", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal });
  } catch {
    return signal.aborted ? { kind: "cancelled" } : { kind: "unavailable", message: "The server could not be reached." };
  }
  const json: unknown = await r.json().catch(() => null);
  // Cancelled while the body was still downloading: the body read fails, but this is a cancellation.
  if (signal.aborted) return { kind: "cancelled" };
  const response = r.ok ? responseOf(json) : null;
  if (response) return { kind: "completed", response, clientMs: Math.round(now() - started) };
  const error = errorOf(json);
  const message = error?.message ?? "The request could not complete.";
  const retry = Number(r.headers.get("retry-after"));
  const retryAfterSeconds = Number.isFinite(retry) && retry > 0 ? retry : null;
  if (r.status === 401) return { kind: "access-required", message };
  if (r.status === 429) return { kind: "rate-limited", message, retryAfterSeconds, source: "application" };
  if (r.status === 503 && error?.code === "provider-rate-limited") return { kind: "rate-limited", message, retryAfterSeconds, source: "provider" };
  if (r.status === 503 && error?.code === "busy") return { kind: "rate-limited", message, retryAfterSeconds, source: "application" };
  if (r.status === 503 && error?.code === "disabled") return { kind: "unavailable", message: UNAVAILABLE };
  if (r.status === 499) return { kind: "cancelled" };
  if (error?.code === "timeout" && (r.status === 504 || r.status === 408)) return { kind: "timed-out", message };
  if (error && PROVIDER_CODES.includes(error.code)) return { kind: "provider-unavailable", message, retryable: error.retryable };
  if (r.status >= 400 && r.status < 500) return { kind: "rejected", message, fields: error?.fields ?? [] };
  return { kind: "unavailable", message };
}
// #endregion
