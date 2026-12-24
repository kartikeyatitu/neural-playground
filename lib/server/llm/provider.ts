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

export interface LlmProvider {
  /** For logs only; never shown to users as a model name. */
  readonly id: string;
  /** Non-streaming generation. Resolves with raw output for the service to validate. */
  generate(call: ProviderCall): Promise<unknown>;
}

/** Expected provider failures. Anything else a provider throws is treated as unexpected. */
export class ProviderError extends Error {
  readonly kind: "rejected" | "unavailable";

  constructor(kind: "rejected" | "unavailable", message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = "ProviderError";
    this.kind = kind;
  }
}
// #endregion
