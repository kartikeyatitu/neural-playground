import "server-only";

/**
 * A deterministic, network-free provider for tests. It is only ever passed in by tests through
 * dependency injection: no route imports it (enforced by lib/server/boundaries.test.ts), no request
 * field selects it, and no environment variable enables it. Its output is labelled as test data.
 */
import { ProviderError, type LlmProvider, type ProviderCall, type ProviderFailure, type ProviderStreamCall } from "./provider";

// #region test-provider
export type TestScenario =
  /** Resolves after `delayMs`, or rejects as soon as the signal aborts. */
  | { readonly kind: "success"; readonly delayMs?: number }
  | { readonly kind: "provider-error"; readonly error: "rejected" | "unavailable"; readonly delayMs?: number }
  /** Throws something that is not a ProviderError. */
  | { readonly kind: "unexpected-error" }
  /** Resolves with output that fails validation. */
  | { readonly kind: "invalid-response" }
  /** Ignores the signal and resolves only after `delayMs` (a provider that cannot be cancelled). */
  | { readonly kind: "ignores-cancellation"; readonly delayMs: number }
  /** Never settles unless aborted. */
  | { readonly kind: "hang" };

export const TEST_OUTPUT_PREFIX = "[test provider output: not a model response]";

/**
 * One step of a scripted stream. Every step may wait `delayMs` first; waits end early when the call's
 * signal aborts, except in `ignore-abort`.
 * - text / activity: yield that provider event;
 * - final: yield the final event; "auto" builds valid output from the text so far;
 * - raw: yield exactly this value (to test validation of malformed events);
 * - fail: throw a ProviderError of that kind; throw: throw something that is not one;
 * - hang: wait until aborted; ignore-abort: wait `ms` whatever the signal says.
 */
export type TestStreamStep =
  | { readonly step: "text"; readonly text: string; readonly delayMs?: number }
  | { readonly step: "activity"; readonly delayMs?: number }
  | { readonly step: "final"; readonly output: "auto" | unknown; readonly delayMs?: number }
  | { readonly step: "raw"; readonly value: unknown; readonly delayMs?: number }
  | { readonly step: "fail"; readonly kind: ProviderFailure; readonly delayMs?: number }
  | { readonly step: "throw" }
  | { readonly step: "hang" }
  | { readonly step: "ignore-abort"; readonly ms: number };

export interface TestProvider extends LlmProvider {
  /** Every call received, so tests can assert that a rejected request never reached the provider. */
  readonly calls: readonly ProviderCall[];
  /** Every streaming call received. */
  readonly streamCalls: readonly ProviderStreamCall[];
  /** How many streams ended (finished, failed or closed early). */
  readonly closedStreams: () => number;
}

/** Valid final output for the text streamed so far, labelled as test data. */
export function testFinalOutput(text: string): unknown {
  return { model: "test-provider", text, stopReason: "end", usage: { inputTokens: 7, outputTokens: 3, cacheReadInputTokens: null, cacheWriteInputTokens: null }, providerRequestId: "req_test_stream" };
}

/** The default script: two labelled text deltas, then valid final output. */
export const DEFAULT_TEST_STREAM: readonly TestStreamStep[] = [
  { step: "activity" },
  { step: "text", text: `${TEST_OUTPUT_PREFIX} ` },
  { step: "text", text: "streamed." },
  { step: "final", output: "auto" },
];

function wait(ms: number, signal: AbortSignal | null): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason);
      return;
    }
    if (ms <= 0) {
      resolve();
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason);
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export function createTestProvider(scenario: TestScenario, options: { readonly stream?: readonly TestStreamStep[] } = {}): TestProvider {
  const calls: ProviderCall[] = [];
  const streamCalls: ProviderStreamCall[] = [];
  let closed = 0;
  const script = options.stream ?? DEFAULT_TEST_STREAM;
  async function* run(call: ProviderStreamCall): AsyncGenerator<unknown, void, undefined> {
    let text = "";
    try {
      for (const s of script) {
        if ("delayMs" in s && s.delayMs !== undefined) await wait(s.delayMs, call.signal);
        if (call.signal.aborted) throw call.signal.reason;
        switch (s.step) {
          case "text":
            text += s.text;
            yield { type: "text", text: s.text };
            break;
          case "activity":
            yield { type: "activity" };
            break;
          case "final":
            yield { type: "final", output: s.output === "auto" ? testFinalOutput(text) : s.output };
            break;
          case "raw":
            yield s.value;
            break;
          case "fail":
            throw new ProviderError(s.kind, `test provider: ${s.kind}`);
          case "throw":
            throw new TypeError("test provider: unexpected failure with internal details");
          case "hang":
            await new Promise<never>((_, reject) => call.signal.addEventListener("abort", () => reject(call.signal.reason), { once: true }));
            break;
          case "ignore-abort":
            await wait(s.ms, null);
            break;
        }
      }
    } finally {
      closed += 1;
    }
  }
  return {
    id: "test-provider",
    calls,
    streamCalls,
    closedStreams: () => closed,
    stream(call) {
      streamCalls.push(call);
      return run(call);
    },
    async generate(call) {
      calls.push(call);
      switch (scenario.kind) {
        case "success":
          await wait(scenario.delayMs ?? 0, call.signal);
          return {
            model: "test-provider",
            text: `${TEST_OUTPUT_PREFIX} ${call.request.messages.length} message(s) received.`,
            stopReason: "end",
            usage: { inputTokens: null, outputTokens: null, cacheReadInputTokens: null, cacheWriteInputTokens: null },
            providerRequestId: null,
          };
        case "provider-error":
          await wait(scenario.delayMs ?? 0, call.signal);
          throw new ProviderError(scenario.error, `test provider: ${scenario.error}`);
        case "unexpected-error":
          throw new TypeError("test provider: unexpected failure with internal details");
        case "invalid-response":
          return { text: 42, stopReason: "maybe" };
        case "ignores-cancellation":
          await wait(scenario.delayMs, null);
          return { model: "test-provider", text: `${TEST_OUTPUT_PREFIX} late`, stopReason: "end", usage: { inputTokens: null, outputTokens: null, cacheReadInputTokens: null, cacheWriteInputTokens: null }, providerRequestId: null };
        case "hang":
          await new Promise<never>((_, reject) => call.signal.addEventListener("abort", () => reject(call.signal.reason), { once: true }));
          throw new Error("unreachable");
      }
    },
  };
}
// #endregion
