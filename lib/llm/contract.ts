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
  /** Streaming only: time to the first text delta. */
  readonly timeToFirstTokenMs: number | null;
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

/** Events of the streaming protocol (implemented in a later milestone). */
export type LlmStreamEvent =
  | { readonly type: "start"; readonly model: string }
  | { readonly type: "delta"; readonly text: string }
  | { readonly type: "done"; readonly response: LlmResponse }
  | { readonly type: "error"; readonly error: LlmError };
// #endregion
