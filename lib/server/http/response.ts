import "server-only";

/**
 * Standard JSON responses for the model API. Every response is uncacheable and carries a request id.
 * Errors use the contract's LlmError: a code, plain words and nothing from server internals.
 */
import type { LlmError, LlmErrorCode } from "../../llm/contract";

// #region error-status
/** HTTP status per error code. "busy" is 429 for a busy session and 503 for a busy instance. */
export const ERROR_STATUS: Readonly<Record<LlmErrorCode, number>> = {
  "invalid-request": 400,
  "payload-too-large": 413,
  "unsupported-media-type": 415,
  unauthenticated: 401,
  forbidden: 403,
  disabled: 503,
  "rate-limited": 429,
  busy: 429,
  // The provider throttled the server's account: the service is temporarily unavailable to everyone.
  "provider-rate-limited": 503,
  "provider-rejected": 502,
  "provider-unavailable": 502,
  "invalid-provider-response": 502,
  timeout: 504,
  // Non-standard "client closed request": the client has gone, so nobody reads this response.
  cancelled: 499,
  internal: 500,
};

const RETRYABLE: readonly LlmErrorCode[] = ["rate-limited", "busy", "provider-rate-limited", "provider-unavailable", "timeout"];

/** A contract error. `retryable` follows the code unless the caller knows better (e.g. a provider account problem). */
export function llmError(code: LlmErrorCode, message: string, extra: Omit<LlmError, "code" | "message" | "retryable"> & { readonly retryable?: boolean } = {}): LlmError {
  const { retryable, ...rest } = extra;
  return { code, message, retryable: retryable ?? RETRYABLE.includes(code), ...rest };
}
// #endregion

// #region json-response
const BASE_HEADERS = { "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Content-Type": "application/json; charset=utf-8" } as const;

export function jsonResponse(body: unknown, status: number, requestId: string, headers: Readonly<Record<string, string>> = {}): Response {
  return new Response(JSON.stringify(body), { status, headers: { ...BASE_HEADERS, "X-Request-Id": requestId, ...headers } });
}

/** An error response. Retry-After (seconds, rounded up) is added when the error says when to retry. */
export function errorResponse(error: LlmError, requestId: string, options: { status?: number; headers?: Readonly<Record<string, string>> } = {}): Response {
  const retry = error.retryAfterMs === undefined ? {} : { "Retry-After": String(Math.max(1, Math.ceil(error.retryAfterMs / 1_000))) };
  return jsonResponse({ error: { ...error, requestId } }, options.status ?? ERROR_STATUS[error.code], requestId, { ...retry, ...options.headers });
}
// #endregion
