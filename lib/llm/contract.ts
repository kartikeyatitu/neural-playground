/**
 * The provider-neutral contract between the Prompt Studio, the server routes and provider adapters.
 * Types only: no provider SDK type appears here, and nothing here performs I/O. Provider-specific
 * parameters are not universal fields; each model declares what it accepts in the capability
 * registry (models.ts), and validation (validate.ts) checks requests against it.
 */

// #region llm-contract-request
export type LlmRole = "user" | "assistant";

export interface LlmMessage {
  readonly role: LlmRole;
  readonly content: string;
}

/** Reasoning effort, where a model supports it. Which levels a model accepts is in its capabilities. */
export const EFFORT_LEVELS = ["low", "medium", "high", "xhigh", "max"] as const;
export type EffortLevel = (typeof EFFORT_LEVELS)[number];

/**
 * Generation settings. Only `maxOutputTokens` applies to every model; every other field is optional
 * and is accepted only when the chosen model's capabilities include it. Sampling parameters are in
 * the contract so the Studio can show and explain them, but no current registry model accepts them.
 */
export interface LlmSettings {
  readonly maxOutputTokens: number;
  readonly effort?: EffortLevel;
  readonly temperature?: number;
  readonly topP?: number;
  readonly topK?: number;
}

export interface LlmRequest {
  /** A model id from the capability registry; the policy decides which ones are allowed. */
  readonly model: string;
  readonly system?: string;
  readonly messages: readonly LlmMessage[];
  readonly settings: LlmSettings;
  /** Streaming is requested explicitly and allowed only when the policy enables it. */
  readonly stream: boolean;
}
// #endregion

// #region llm-contract-response
export type LlmStopReason = "end" | "max-tokens" | "refusal" | "other";

/**
 * Token counts exactly as the provider reported them. `null` means "not reported", never zero:
 * the Studio shows "—" for null and never estimates.
 */
export interface LlmUsage {
  readonly inputTokens: number | null;
  readonly outputTokens: number | null;
  readonly cacheReadInputTokens: number | null;
  readonly cacheWriteInputTokens: number | null;
}

/** Durations measured on the server around the provider call; `null` when not measured. */
export interface LlmServerTiming {
  readonly totalMs: number | null;
  /**
   * Streaming only: from the start of the provider call to the first non-empty text delta the server
   * received. It is the first *visible text*, not the first token: thinking tokens and any text the
   * provider batches into one delta come before it, and the provider does not report token timing.
   */
  readonly timeToFirstTextMs: number | null;
}

export interface LlmResponse {
  /** The model id the provider reports having used. */
  readonly model: string;
  readonly text: string;
  readonly stopReason: LlmStopReason;
  readonly usage: LlmUsage;
  readonly timing: LlmServerTiming;
  /** The provider's request id, for support; never a secret. */
  readonly providerRequestId: string | null;
}
// #endregion

// #region llm-contract-errors
export type LlmErrorCode =
  | "invalid-request"
  | "payload-too-large"
  | "unsupported-media-type"
  | "unauthenticated"
  | "forbidden"
  | "disabled"
  | "rate-limited"
  | "busy"
  /** The model provider is throttling the server's account: not the application's own limits. */
  | "provider-rate-limited"
  | "provider-rejected"
  | "provider-unavailable"
  | "invalid-provider-response"
  | "timeout"
  | "cancelled"
  | "internal";

export interface LlmFieldError {
  /** Where the problem is, e.g. "messages[2].content" or "settings.temperature". */
  readonly path: string;
  readonly message: string;
}

/** What a client may see about a failure: a code, plain words, and nothing from server internals. */
export interface LlmError {
  readonly code: LlmErrorCode;
  readonly message: string;
  readonly retryable: boolean;
  readonly retryAfterMs?: number;
  readonly fields?: readonly LlmFieldError[];
  /** Safe identifier of the request, for support; never a secret. */
  readonly requestId?: string;
}

// #endregion

// #region llm-contract-stream
/**
 * Events of the streaming protocol (M5), sent as Server-Sent Events by POST /api/llm/generate when a
 * request asks for `stream: true`. Provider-neutral: no provider event ever reaches the client.
 *
 * Order: exactly one `start`; then zero or more `delta`; then exactly one terminal event, `done` or
 * `error`; then the stream closes. Nothing follows a terminal event. A stream that closes without
 * one was interrupted (for example by the network), and a client must treat it as failed.
 *
 * - `start`: the server accepted the request and the provider has begun answering. Errors before
 *   this point (authentication, validation, limits, provider refusals) are ordinary HTTP errors.
 * - `delta`: the next piece of answer text, in order. Hidden reasoning is never sent.
 * - `done`: the complete normalized response. Its `text` is exactly the concatenated deltas, and its
 *   usage is the provider's final report.
 * - `error`: the stream failed after it started. Text already sent stays a partial answer.
 */
export type LlmStreamEvent =
  | { readonly type: "start"; readonly model: string; readonly requestId: string }
  | { readonly type: "delta"; readonly text: string }
  | { readonly type: "done"; readonly response: LlmResponse }
  | { readonly type: "error"; readonly error: LlmError };
// #endregion
