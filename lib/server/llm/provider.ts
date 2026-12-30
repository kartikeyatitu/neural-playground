import "server-only";

/**
 * The provider boundary. Application code depends on this interface, never on a vendor SDK; an
 * adapter per provider (Anthropic in M4, others later) implements it. A provider returns `unknown`
 * on purpose: its output is untrusted until the service has validated and normalized it.
 */
import type { EffortLevel, LlmRequest } from "../../llm/contract";
import type { ModelCapabilities } from "../../llm/models";

// #region provider-interface
export interface ProviderCall {
  /** Already validated against the capability registry and the policy. */
  readonly request: LlmRequest;
  readonly model: ModelCapabilities;
  /** The effective effort (requested or the model's default), so the adapter never relies on provider defaults. */
  readonly effort: EffortLevel | undefined;
  /** Aborts on timeout or client cancellation. Adapters must pass it to their HTTP client. */
  readonly signal: AbortSignal;
  /**
   * What is left of the request deadline when the call starts, in milliseconds. Adapters give it to
   * their HTTP client as its own timeout, so no layer waits longer than the request may last.
   */
  readonly timeoutMs: number;
}

export interface ProviderStreamCall extends ProviderCall {
  /**
   * The longest gap allowed between two provider events. The service enforces it; adapters also give
   * it to their client as a backstop.
   */
  readonly idleTimeoutMs: number;
}

/**
 * What a streaming adapter yields. The events are provider-neutral and still untrusted (the service
 * validates each one):
 * - `{ type: "text", text }`: the next piece of answer text, in order;
 * - `{ type: "activity" }`: the provider is still working but sent no answer text (reasoning, a
 *   keep-alive, a block boundary). It only resets the idle timer;
 * - `{ type: "final", output }`: the end of the answer, with `output` in the same shape `generate`
 *   resolves with. Its text must equal the text events joined.
 */
export type ProviderStreamEvent = { readonly type: "text"; readonly text: string } | { readonly type: "activity" } | { readonly type: "final"; readonly output: unknown };

export interface LlmProvider {
  /** For logs only; never shown to users as a model name. */
  readonly id: string;
  /** Non-streaming generation. Resolves with raw output for the service to validate. */
  generate(call: ProviderCall): Promise<unknown>;
  /**
   * Streaming generation: provider events in order (see ProviderStreamEvent), typed `unknown`
   * because they are untrusted. The iteration must stop when `call.signal` aborts, and calling the
   * iterator's `return()` must release the provider connection.
   */
  stream(call: ProviderStreamCall): AsyncIterable<unknown>;
}

/**
 * Expected provider failures, in provider-neutral categories. An adapter translates its SDK's errors
 * into these; the service turns them into contract errors. Anything else a provider throws is
 * treated as unexpected and reported without its details.
 *
 * - rejected: the provider refused this request (bad request, unknown model, too large).
 * - auth: the server's credentials or permissions were refused: a deployment problem.
 * - account: the provider account cannot be used right now (billing, a spend limit).
 * - rate-limited: the provider is throttling this account (not the application's own limits).
 * - overloaded / unavailable: the provider or the network failed; possibly temporary.
 * - timeout / cancelled: the call ran out of time or was aborted.
 * - invalid-response: the provider answered with something the adapter cannot accept.
 */
export type ProviderFailure = "rejected" | "auth" | "account" | "rate-limited" | "overloaded" | "unavailable" | "timeout" | "cancelled" | "invalid-response";

export class ProviderError extends Error {
  readonly kind: ProviderFailure;
  /** How long the provider asked us to wait, when it said so (already bounded by the adapter). */
  readonly retryAfterMs: number | undefined;
  /** The provider's id for the failed request, for logs and support. Never a secret. */
  readonly providerRequestId: string | undefined;

  constructor(kind: ProviderFailure, message: string, options: { readonly cause?: unknown; readonly retryAfterMs?: number; readonly providerRequestId?: string } = {}) {
    super(message, options.cause === undefined ? undefined : { cause: options.cause });
    this.name = "ProviderError";
    this.kind = kind;
    this.retryAfterMs = options.retryAfterMs;
    this.providerRequestId = options.providerRequestId;
  }
}
// #endregion
