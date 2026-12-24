/**
 * A scripted stand-in for a model, for tests and lessons. It returns the text it was given, in order,
 * per step id: nothing is generated, and its outputs must never be presented as model responses.
 * Delays are simulated with timers so tests can check concurrency and cancellation.
 */
import type { ModelFn, ModelRequest } from "./async-chain";

// #region mock-model
export type MockReply = { readonly text: string; readonly delayMs?: number } | { readonly error: string; readonly delayMs?: number };

export interface MockModel {
  readonly model: ModelFn;
  /** Every request received, in arrival order, so tests can inspect the prompts sent. */
  readonly requests: readonly ModelRequest[];
}

/** Resolves after `ms`, or rejects with the signal's reason as soon as it aborts. */
export function wait(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(signal.reason);
      return;
    }
    if (ms <= 0) {
      resolve();
      return;
    }
    // Both callbacks run later, after both constants exist.
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

/**
 * Replies are consumed in order for each step id. A step with no reply left rejects, so a test
 * fails loudly when the executor makes more requests than the script expects.
 */
export function createMockModel(script: Readonly<Record<string, readonly MockReply[]>>): MockModel {
  const requests: ModelRequest[] = [];
  const used: Record<string, number> = {};
  const model: ModelFn = async (request, signal) => {
    requests.push(request);
    const index = used[request.stepId] ?? 0;
    used[request.stepId] = index + 1;
    const reply = Object.hasOwn(script, request.stepId) ? script[request.stepId]?.[index] : undefined;
    if (!reply) throw new Error(`The mock has no reply ${index + 1} for step "${request.stepId}".`);
    await wait(reply.delayMs ?? 0, signal);
    if ("error" in reply) throw new Error(reply.error);
    return reply.text;
  };
  return { model, requests };
}
// #endregion
