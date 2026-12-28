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
  return { model, text, stopReason: stop, usage: tokens, timing: { totalMs, timeToFirstTextMs: null }, providerRequestId };
}
// #endregion

// #region execute-generation
const timedOut = (): Extract<ExecutionResult, { ok: false }> => ({ ok: false, error: llmError("timeout", "The model did not answer in time."), diagnostic: "deadline" });
const callerCancelled = (): Extract<ExecutionResult, { ok: false }> => ({ ok: false, error: llmError("cancelled", "The request was cancelled."), diagnostic: "caller-aborted" });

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

// #region execute-stream
/** A failure as the pipeline needs it: the client-facing error and a diagnostic for the logs. */
export type StreamFailure = Extract<ExecutionResult, { ok: false }>;

/** One step of a streaming execution: answer text, or exactly one terminal step. */
export type StreamStep = { readonly type: "delta"; readonly text: string } | { readonly type: "done"; readonly response: LlmResponse } | { readonly type: "error"; readonly failure: StreamFailure };

export interface StreamExecution {
  /**
   * Resolves when the provider has produced its first event (null: the stream has begun), or with the
   * failure if it failed, timed out or was cancelled first. Until then nothing has been sent to the
   * client, so the pipeline can still answer with an ordinary HTTP error.
   */
  readonly opened: Promise<StreamFailure | null>;
  /**
   * The next step, pulled one at a time (backpressure: the provider is read only as fast as the client
   * reads). After a terminal step it resolves with null. Never rejects.
   */
  next(): Promise<StreamStep | null>;
  /** The client has gone: aborts the provider. A pending or later next() ends with "cancelled". */
  cancel(): void;
  /** Settles when the provider's own work has finished, so capacity is released only then. */
  readonly settled: Promise<void>;
  /** Server timing so far: from the start of the call to the first non-empty text, and in total. */
  readonly timing: () => { readonly firstTextMs: number | null; readonly totalMs: number };
}

export interface StreamServiceOptions extends ServiceOptions {
  /** The longest gap allowed between provider events, including before the first one. */
  readonly idleTimeoutMs: number;
}

const idleTimedOut = (): StreamFailure => ({ ok: false, error: llmError("timeout", "The model stopped sending for too long."), diagnostic: "idle" });
const invalidStream = (diagnostic: string): StreamFailure => ({ ok: false, error: llmError("invalid-provider-response", "The model service returned an invalid response."), diagnostic });

const finishedStream = (failure: StreamFailure): StreamExecution => {
  let sent = false;
  return {
    opened: Promise.resolve(failure),
    next: () => {
      if (sent) return Promise.resolve(null);
      sent = true;
      return Promise.resolve({ type: "error", failure });
    },
    cancel: () => undefined,
    settled: Promise.resolve(),
    timing: () => ({ firstTextMs: null, totalMs: 0 }),
  };
};

/**
 * Starts one streaming provider call. It has the same guarantees as executeGeneration:
 * - a request already cancelled, or with no time left, never reaches the provider;
 * - one deadline for the whole stream;
 * - the caller's signal cancels it;
 * - `settled` follows the provider's real completion.
 *
 * Streaming adds an idle timeout between provider events, and a check that the final output's text
 * equals the text that was streamed. A provider that ignores its abort signal cannot hold a step
 * open: every wait is raced against the abort.
 */
export function executeStream(request: LlmRequest, model: ModelCapabilities, callerSignal: AbortSignal, options: StreamServiceOptions): StreamExecution {
  const budgetMs = Math.floor(options.timeoutMs);
  if (callerSignal.aborted) return finishedStream(notStartedFailure("cancelled"));
  if (!(budgetMs > 0)) return finishedStream(notStartedFailure("timeout"));
  const idleMs = Math.max(1, Math.min(Math.floor(options.idleTimeoutMs), budgetMs));

  const controller = new AbortController();
  const started = options.now();
  let reason: "timeout" | "idle" | "cancelled" | null = null;
  const abort = (why: "timeout" | "idle" | "cancelled") => {
    if (reason === null) reason = why;
    controller.abort(new Error(why));
    // A timer can fire, or the caller can leave, while nobody is pulling (a client that stopped reading).
    // Clean up now instead of on the next pull: close the provider stream so `settled`, and with it the
    // lease, can resolve (PR #24 review). The terminal step stays owed to the next next().
    finish();
  };
  const onCallerAbort = () => abort("cancelled");
  const deadline = setTimeout(() => abort("timeout"), budgetMs);
  let idle = setTimeout(() => abort("idle"), idleMs);
  const touch = () => {
    clearTimeout(idle);
    idle = setTimeout(() => abort("idle"), idleMs);
  };
  callerSignal.addEventListener("abort", onCallerAbort, { once: true });
  const aborted = new Promise<"aborted">((resolve) => {
    if (controller.signal.aborted) resolve("aborted");
    else controller.signal.addEventListener("abort", () => resolve("aborted"), { once: true });
  });

  let iterator: AsyncIterator<unknown> | null = null;
  let invoked = false;
  let finished = false;
  let text = "";
  let firstTextMs: number | null = null;
  const elapsed = () => Math.max(0, Math.round(options.now() - started));
  // Every provider promise the service waits on, so `settled` knows when the provider is really done.
  let pending: Promise<unknown> = Promise.resolve();
  const track = <T>(p: Promise<T>): Promise<T> => {
    pending = pending.then(() => p).then(
      () => undefined,
      () => undefined,
    );
    return p;
  };
  let resolveSettled: () => void = () => undefined;
  const settled = new Promise<void>((resolve) => {
    resolveSettled = resolve;
  });

  const abortedFailure = (): StreamFailure => (reason === "timeout" ? (invoked ? timedOut() : notStartedFailure("timeout")) : reason === "idle" ? idleTimedOut() : invoked ? callerCancelled() : notStartedFailure("cancelled"));

  /** Ends the execution once: stops the timers, closes the provider iterator, then settles. */
  const finish = () => {
    if (finished) return;
    finished = true;
    clearTimeout(deadline);
    clearTimeout(idle);
    callerSignal.removeEventListener("abort", onCallerAbort);
    if (!controller.signal.aborted) controller.abort(new Error("finished"));
    const closing = iterator?.return ? track(Promise.resolve().then(() => iterator?.return?.())) : Promise.resolve();
    // A rejecting return() is the provider's failure to clean up, not ours. It is observed here, so it
    // can never become an unhandled rejection (`finally()` would pass the rejection on to a new promise
    // that nobody handles), and settlement waits for it either way (final M5 review).
    const settle = () => {
      void pending.then(resolveSettled, resolveSettled);
    };
    void closing.then(settle, settle);
  };

  /** One raw provider event, waited for against the abort. "aborted" when the abort came first. */
  const pull = async (): Promise<IteratorResult<unknown> | "aborted" | { readonly thrown: unknown }> => {
    if (iterator === null) return "aborted";
    const next = track(iterator.next());
    return Promise.race([next.then((r) => r, (thrown: unknown) => ({ thrown })), aborted]);
  };

  // Starts the provider in a microtask, as executeGeneration does; an abort while queued still wins.
  const start = Promise.resolve().then(() => {
    if (controller.signal.aborted) return;
    invoked = true;
    const timeoutMs = Math.max(1, budgetMs - elapsed());
    iterator = options.provider.stream({ request, model, effort: effectiveEffort(request, model), signal: controller.signal, timeoutMs, idleTimeoutMs: idleMs })[Symbol.asyncIterator]();
  });

  /** One raw provider event in client terms: a step, or "continue" for activity and empty text. */
  const handle = (raw: Awaited<ReturnType<typeof pull>>): StreamStep | "continue" => {
    if (raw === "aborted") return { type: "error", failure: abortedFailure() };
    if ("thrown" in raw) return { type: "error", failure: reason !== null ? abortedFailure() : streamProviderFailure(raw.thrown) };
    if (raw.done === true) return { type: "error", failure: reason !== null ? abortedFailure() : invalidStream("stream-incomplete") };
    touch();
    const event = raw.value;
    if (!isRecord(event)) return { type: "error", failure: invalidStream("stream-malformed-event") };
    if (event.type === "activity") return "continue";
    if (event.type === "text") {
      if (typeof event.text !== "string") return { type: "error", failure: invalidStream("stream-malformed-text") };
      if (event.text === "") return "continue";
      if (text.length + event.text.length > MAX_RESPONSE_TEXT) return { type: "error", failure: invalidStream("stream-too-long") };
      text += event.text;
      if (firstTextMs === null) firstTextMs = elapsed();
      return { type: "delta", text: event.text };
    }
    if (event.type === "final") {
      const response = normalizeProviderOutput(event.output, elapsed());
      if (!response) return { type: "error", failure: invalidStream("invalid-output") };
      // The final text must be exactly what was streamed, or the client would show something else.
      if (response.text !== text) return { type: "error", failure: invalidStream("stream-text-mismatch") };
      return { type: "done", response: { ...response, timing: { totalMs: response.timing.totalMs, timeToFirstTextMs: firstTextMs } } };
    }
    return { type: "error", failure: invalidStream("stream-unknown-event") };
  };

  /** Reads provider events until one matters to the client: text, the final output or an end. */
  const advance = async (): Promise<StreamStep> => {
    for (;;) {
      const step = handle(await pull());
      if (step !== "continue") return step;
    }
  };

  // The stream opens on the provider's first event of any kind (for Anthropic, message_start). Until
  // then the pipeline can still answer with an ordinary HTTP error. A step decided by that first event
  // (text, or an end) is kept for the first next().
  let first: StreamStep | null = null;
  const opened: Promise<StreamFailure | null> = (async () => {
    try {
      await start;
    } catch (thrown) {
      // provider.stream() threw synchronously.
      const failure = reason !== null ? abortedFailure() : streamProviderFailure(thrown);
      first = { type: "error", failure };
      finish();
      return failure;
    }
    if (iterator === null) {
      const failure = abortedFailure();
      first = { type: "error", failure };
      finish();
      return failure;
    }
    const step = handle(await pull());
    if (step === "continue") return null;
    first = step;
    if (step.type === "error") {
      finish();
      return step.failure;
    }
    if (step.type === "done") finish();
    return null;
  })();

  let ended = false;
  return {
    opened,
    async next() {
      if (ended) return null;
      await opened;
      let step: StreamStep;
      if (first !== null) {
        step = first;
        first = null;
      } else if (finished) {
        // Finished without a terminal step yet (cancel() ran first): that step is still owed, exactly once.
        ended = true;
        return reason !== null ? { type: "error", failure: abortedFailure() } : null;
      } else {
        step = await advance();
      }
      if (step.type !== "delta") {
        ended = true;
        finish();
      }
      return step;
    },
    cancel() {
      // abort() also cleans up, so a client gone between two pulls does not hold the lease.
      abort("cancelled");
    },
    settled,
    timing: () => ({ firstTextMs, totalMs: elapsed() }),
  };
}

/** A stream that never reached the provider. */
function notStartedFailure(why: "timeout" | "cancelled"): StreamFailure {
  const result = notStartedResult(why);
  if (result.ok) throw new Error("unreachable");
  return result;
}

function streamProviderFailure(error: unknown): StreamFailure {
  const result = providerFailure(error);
  if (result.ok) throw new Error("unreachable");
  return result;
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
