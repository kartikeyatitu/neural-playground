import "server-only";

/**
 * The LLM service: runs one provider call for a request that has already passed every guard. It
 * owns the deadline, cancellation, timing and the validation of what the provider returned. It does
 * not authorize or apply policy (the execution pipeline does, once), so there is no second path
 * around those checks; it only ever receives requests from that pipeline.
 */
import type { LlmError, LlmRequest, LlmResponse, LlmStopReason, LlmUsage } from "../../llm/contract";
import type { ModelCapabilities } from "../../llm/models";
import { effectiveEffort } from "../../llm/policy";
import { llmError } from "../http/response";
import { ProviderError, type LlmProvider } from "./provider";

// #region service-types
export type ExecutionResult =
  | { readonly ok: true; readonly response: LlmResponse }
  /** `diagnostic` and `providerRequestId` are for server logs; only `error` reaches the client. */
  | { readonly ok: false; readonly error: LlmError; readonly diagnostic: string; readonly providerRequestId?: string };

export interface Execution {
  /** Settles at the latest at the deadline, even if the provider ignores cancellation. */
  readonly result: Promise<ExecutionResult>;
  /**
   * Settles when the provider's own work has finished (or failed). After a timeout this can be
   * later than `result`: capacity must not be released before it (see the lease handling).
   */
  readonly settled: Promise<void>;
}

export interface ServiceOptions {
  readonly provider: LlmProvider;
  readonly timeoutMs: number;
  /** Monotonic milliseconds, injected so tests control time. */
  readonly now: () => number;
}

/** Upper bound on returned text, independent of any provider: far above any allowed output. */
export const MAX_RESPONSE_TEXT = 1_000_000;
const STOP_REASONS: readonly LlmStopReason[] = ["end", "max-tokens", "refusal", "other"];
// #endregion

// #region normalize-output
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const count = (v: unknown): number | null | undefined => (v === null ? null : typeof v === "number" && Number.isSafeInteger(v) && v >= 0 ? v : undefined);

/**
 * Validates raw provider output and builds the contract response. Timing is the service's own
 * measurement, never a provider claim. Returns null for anything malformed.
 */
export function normalizeProviderOutput(raw: unknown, totalMs: number): LlmResponse | null {
  if (!isRecord(raw)) return null;
  const { text, stopReason, model, usage, providerRequestId } = raw;
  if (typeof text !== "string" || text.length > MAX_RESPONSE_TEXT || !text.isWellFormed()) return null;
  const stop = STOP_REASONS.find((s) => s === stopReason);
  if (!stop || typeof model !== "string" || model === "" || model.length > 100) return null;
  if (providerRequestId !== null && (typeof providerRequestId !== "string" || providerRequestId.length > 200)) return null;
  if (!isRecord(usage)) return null;
  const parsed = { input: count(usage.inputTokens), output: count(usage.outputTokens), read: count(usage.cacheReadInputTokens), write: count(usage.cacheWriteInputTokens) };
  if (parsed.input === undefined || parsed.output === undefined || parsed.read === undefined || parsed.write === undefined) return null;
  const tokens: LlmUsage = { inputTokens: parsed.input, outputTokens: parsed.output, cacheReadInputTokens: parsed.read, cacheWriteInputTokens: parsed.write };
  return { model, text, stopReason: stop, usage: tokens, timing: { totalMs, timeToFirstTokenMs: null }, providerRequestId };
}
// #endregion

// #region execute-generation
const timedOut = (): ExecutionResult => ({ ok: false, error: llmError("timeout", "The model did not answer in time."), diagnostic: "deadline" });
const callerCancelled = (): ExecutionResult => ({ ok: false, error: llmError("cancelled", "The request was cancelled."), diagnostic: "caller-aborted" });

/** Thrown inside the service when an abort arrived before the provider was called; never escapes. */
class NotStartedError extends Error {}

/** An execution that never reached the provider: nothing to wait for and no capacity held. */
function notStarted(why: "timeout" | "cancelled"): Execution {
  return { result: Promise.resolve(notStartedResult(why)), settled: Promise.resolve() };
}

/**
 * Starts one provider call with `options.timeoutMs`, the part of the request deadline that is left.
 * The provider receives a signal that aborts on that deadline or when the caller's signal aborts.
 * `result` races the provider against that abort, because Promise.race alone would not stop the
 * losing promise; `settled` tracks the provider's real completion separately.
 *
 * A request that is already cancelled, or has no time left, never reaches the provider. The check is
 * repeated just before the call, because an abort can arrive while the call is queued.
 */
export function executeGeneration(request: LlmRequest, model: ModelCapabilities, callerSignal: AbortSignal, options: ServiceOptions): Execution {
  const budgetMs = Math.floor(options.timeoutMs);
  if (callerSignal.aborted) return notStarted("cancelled");
  if (!(budgetMs > 0)) return notStarted("timeout");

  const controller = new AbortController();
  const started = options.now();
  let reason: "timeout" | "cancelled" | null = null;
  let invoked = false;
  const abort = (why: "timeout" | "cancelled") => {
    if (reason === null) reason = why;
    controller.abort(new Error(why));
  };
  const onCallerAbort = () => abort("cancelled");
  const timer = setTimeout(() => abort("timeout"), budgetMs);
  callerSignal.addEventListener("abort", onCallerAbort, { once: true });

  // Promise.resolve().then(...) turns a synchronous throw inside generate() into a rejection.
  const work = Promise.resolve().then(() => {
    if (controller.signal.aborted) throw new NotStartedError();
    invoked = true;
    const timeoutMs = Math.max(1, budgetMs - Math.max(0, Math.round(options.now() - started)));
    return options.provider.generate({ request, model, effort: effectiveEffort(request, model), signal: controller.signal, timeoutMs });
  });
  const settled = work.then(
    () => undefined,
    () => undefined,
  );
  void settled.finally(() => {
    clearTimeout(timer);
    callerSignal.removeEventListener("abort", onCallerAbort);
  });

  const aborted = new Promise<ExecutionResult>((resolve) => {
    const finish = () => {
      if (invoked) resolve(reason === "timeout" ? timedOut() : callerCancelled());
      else resolve(notStartedResult(reason));
    };
    if (controller.signal.aborted) finish();
    else controller.signal.addEventListener("abort", finish, { once: true });
  });

  const completed = work.then(
    (raw): ExecutionResult => {
      const response = normalizeProviderOutput(raw, Math.max(0, Math.round(options.now() - started)));
      return response ? { ok: true, response } : { ok: false, error: llmError("invalid-provider-response", "The model service returned an invalid response."), diagnostic: "invalid-output" };
    },
    (error: unknown): ExecutionResult => {
      if (error instanceof NotStartedError) return notStartedResult(reason);
      if (reason !== null) return reason === "timeout" ? timedOut() : callerCancelled();
      return providerFailure(error);
    },
  );

  // Whichever settles first wins; a provider that answers after the deadline is ignored.
  return { result: Promise.race([completed, aborted]), settled };
}

function notStartedResult(reason: "timeout" | "cancelled" | null): ExecutionResult {
  return reason === "timeout"
    ? { ok: false, error: llmError("timeout", "The request ran out of time before the model was called."), diagnostic: "deadline-before-start" }
    : { ok: false, error: llmError("cancelled", "The request was cancelled."), diagnostic: "caller-aborted-before-start" };
}

// #endregion

// #region provider-failures
const UNAVAILABLE_HERE = "The model service is not available for this deployment.";

/**
 * Expected provider failures become contract errors with fixed wording; the provider's own message
 * never reaches the client. Account and credential problems are not retryable by the user, and the
 * provider's throttling is told apart from the application's own rate limits.
 */
function providerFailure(error: unknown): ExecutionResult {
  if (!(error instanceof ProviderError)) return { ok: false, error: llmError("provider-unavailable", "The model service is unavailable."), diagnostic: "provider-unexpected" };
  const id = error.providerRequestId === undefined ? {} : { providerRequestId: error.providerRequestId };
  const fail = (e: LlmError): ExecutionResult => ({ ok: false, error: e, diagnostic: `provider-${error.kind}`, ...id });
  switch (error.kind) {
    case "rejected":
      return fail(llmError("provider-rejected", "The model service rejected the request."));
    case "auth":
    case "account":
      return fail(llmError("provider-unavailable", UNAVAILABLE_HERE, { retryable: false }));
    case "rate-limited":
      return fail(llmError("provider-rate-limited", "The model service is receiving too many requests. Try again shortly.", error.retryAfterMs === undefined ? {} : { retryAfterMs: error.retryAfterMs }));
    case "overloaded":
      return fail(llmError("provider-unavailable", "The model service is overloaded. Try again shortly."));
    case "unavailable":
      return fail(llmError("provider-unavailable", "The model service is unavailable."));
    case "timeout":
      return fail(llmError("timeout", "The model did not answer in time."));
    case "cancelled":
      return fail(llmError("cancelled", "The request was cancelled."));
    case "invalid-response":
      return fail(llmError("invalid-provider-response", "The model service returned an invalid response."));
  }
}
// #endregion
