import "server-only";

/**
 * A deterministic, network-free provider for tests. It is only ever passed in by tests through
 * dependency injection: no route imports it (enforced by lib/server/boundaries.test.ts), no request
 * field selects it, and no environment variable enables it. Its output is labelled as test data.
 */
import { ProviderError, type LlmProvider, type ProviderCall } from "./provider";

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

export interface TestProvider extends LlmProvider {
  /** Every call received, so tests can assert that a rejected request never reached the provider. */
  readonly calls: readonly ProviderCall[];
}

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

export function createTestProvider(scenario: TestScenario): TestProvider {
  const calls: ProviderCall[] = [];
  return {
    id: "test-provider",
    calls,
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
