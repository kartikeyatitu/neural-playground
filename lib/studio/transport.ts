/**
 * The Prompt Studio's HTTP client for the model API. `fetch` is injected, so every server answer is
 * mapped to a Studio outcome in plain unit tests. Runs in the browser: it never sees a secret (the
 * session is an HttpOnly cookie the browser attaches by itself) and imports nothing server-only.
 */
import { EFFORT_LEVELS, type EffortLevel, type LlmFieldError, type LlmResponse, type LlmStopReason } from "../llm/contract";
import { findModel } from "../llm/models";
import { DEFAULT_POLICY, policyWithLimits, validatePolicy, type ExecutionLimits } from "../llm/policy";

// #region studio-transport
export type Fetch = (input: string, init?: RequestInit) => Promise<Response>;

export interface ExecutionStatus {
  readonly executionAvailable: boolean;
  readonly signedIn: boolean;
  /** The server's published limits; present exactly when execution is available. */
  readonly limits: ExecutionLimits | null;
}

const UNAVAILABLE_STATUS: ExecutionStatus = { executionAvailable: false, signedIn: false, limits: null };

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
  | { readonly kind: "unavailable"; readonly message: string }
  /** Streaming only: the stream broke off without a terminal event, or the server sent an invalid one. */
  | { readonly kind: "interrupted"; readonly message: string };

const UNAVAILABLE = "Model execution is not available yet.";

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** The code, message, retry advice and field errors of an API error body, or null when the body is not one. */
export function errorOf(body: unknown): { readonly code: string; readonly message: string; readonly retryable: boolean; readonly fields: readonly LlmFieldError[] } | null {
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
export function responseOf(body: unknown): LlmResponse | null {
  if (!isRecord(body) || !isRecord(body.response)) return null;
  const { model, text, stopReason, usage, timing, providerRequestId } = body.response;
  const stop = STOP_REASONS.find((s) => s === stopReason);
  if (typeof model !== "string" || typeof text !== "string" || !stop || !isRecord(usage) || !isRecord(timing)) return null;
  return {
    model,
    text,
    stopReason: stop,
    usage: { inputTokens: countOrNull(usage.inputTokens), outputTokens: countOrNull(usage.outputTokens), cacheReadInputTokens: countOrNull(usage.cacheReadInputTokens), cacheWriteInputTokens: countOrNull(usage.cacheWriteInputTokens) },
    timing: { totalMs: countOrNull(timing.totalMs), timeToFirstTextMs: countOrNull(timing.timeToFirstTextMs) },
    providerRequestId: typeof providerRequestId === "string" ? providerRequestId : null,
  };
}

const positiveInt = (v: unknown): v is number => typeof v === "number" && Number.isSafeInteger(v) && v >= 1;
const strings = (v: unknown): readonly string[] | null => (Array.isArray(v) && v.every((x) => typeof x === "string") ? v : null);

/**
 * Published limits, checked field by field: every model must be in this build's registry, every
 * effort level known, every size a positive whole number, and the result a valid policy. Anything
 * else is null, and the status is then treated as unavailable rather than guessed.
 */
export function parseExecutionLimits(value: unknown): ExecutionLimits | null {
  if (!isRecord(value)) return null;
  const models = strings(value.allowedModels);
  const efforts = strings(value.allowedEffort);
  const { defaultModel, maxOutputTokens, maxMessages, maxInputCharacters, maxMessageCharacters, streaming } = value;
  if (!models || !efforts || typeof defaultModel !== "string" || typeof streaming !== "boolean") return null;
  if (!positiveInt(maxOutputTokens) || !positiveInt(maxMessages) || !positiveInt(maxInputCharacters) || !positiveInt(maxMessageCharacters)) return null;
  if (!models.every((id) => findModel(id) !== null)) return null;
  const allowedEffort = efforts.filter((e): e is EffortLevel => EFFORT_LEVELS.some((l) => l === e));
  if (allowedEffort.length !== efforts.length) return null;
  const limits: ExecutionLimits = { allowedModels: [...models], defaultModel, allowedEffort, maxOutputTokens, maxMessages, maxInputCharacters, maxMessageCharacters, streaming };
  return validatePolicy(policyWithLimits(DEFAULT_POLICY, limits)).length === 0 ? limits : null;
}

/**
 * GET /api/llm/session. Any failure means "not available": the Studio never assumes access. An
 * "available" answer without valid limits is treated as unavailable too, so the Studio never offers
 * settings it could not check.
 */
export async function fetchExecutionStatus(fetchFn: Fetch): Promise<ExecutionStatus> {
  try {
    const r = await fetchFn("/api/llm/session", { method: "GET", credentials: "same-origin", cache: "no-store" });
    const body: unknown = r.ok ? await r.json() : null;
    if (isRecord(body) && typeof body.executionAvailable === "boolean" && typeof body.signedIn === "boolean") {
      if (!body.executionAvailable) return UNAVAILABLE_STATUS;
      const limits = parseExecutionLimits(body.limits);
      if (limits) return { executionAvailable: true, signedIn: body.signedIn, limits };
    }
  } catch {
    // Offline or blocked: treat as unavailable.
  }
  return UNAVAILABLE_STATUS;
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
  return outcomeOfErrorResponse(r, json);
}

/** A non-success HTTP answer as an outcome (shared by the JSON and the streaming requests). */
export function outcomeOfErrorResponse(r: Response, json: unknown): RemoteOutcome {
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
