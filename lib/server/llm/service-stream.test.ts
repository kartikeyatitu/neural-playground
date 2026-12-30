import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { LlmRequest } from "../../llm/contract";
import { findModel } from "../../llm/models";
import type { LlmProvider } from "./provider";
import { executeStream, MAX_RESPONSE_TEXT, type StreamExecution, type StreamStep } from "./service";
import { createTestProvider, testFinalOutput, type TestStreamStep } from "./test-provider";

const HAIKU = findModel("claude-haiku-5-5");
if (!HAIKU) throw new Error("missing model");
const request: LlmRequest = { model: "claude-haiku-5-5", messages: [{ role: "user", content: "hi" }], settings: { maxOutputTokens: 64, effort: "low" }, stream: true };

function start(script: readonly TestStreamStep[], options: { timeoutMs?: number; idleTimeoutMs?: number; signal?: AbortSignal } = {}) {
  const provider = createTestProvider({ kind: "success" }, { stream: script });
  const execution = executeStream(request, HAIKU as NonNullable<typeof HAIKU>, options.signal ?? new AbortController().signal, { provider, timeoutMs: options.timeoutMs ?? 10_000, idleTimeoutMs: options.idleTimeoutMs ?? 2_000, now: () => Date.now() });
  return { provider, execution };
}

/** Every step until the end (null). */
async function drain(execution: StreamExecution): Promise<StreamStep[]> {
  const steps: StreamStep[] = [];
  for (;;) {
    const step = await execution.next();
    if (step === null) return steps;
    steps.push(step);
  }
}
const codeOf = (step: StreamStep | undefined) => (step?.type === "error" ? step.failure.error.code : step?.type);
const diagnosticOf = (step: StreamStep | undefined) => (step?.type === "error" ? step.failure.diagnostic : undefined);

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(0);
});
afterEach(() => vi.useRealTimers());

// #region tests-service-stream
describe("executeStream", () => {
  it("streams text deltas in order, then one done with provider usage and server timing", async () => {
    const { execution, provider } = start([{ step: "activity" }, { step: "text", text: "SELECT", delayMs: 120 }, { step: "text", text: " 1;", delayMs: 30 }, { step: "final", output: "auto", delayMs: 10 }]);
    const pending = drain(execution);
    await vi.runAllTimersAsync();
    const steps = await pending;
    expect(steps.map((s) => (s.type === "delta" ? s.text : s.type))).toEqual(["SELECT", " 1;", "done"]);
    const done = steps[2];
    if (done?.type !== "done") throw new Error("expected done");
    expect(done.response).toMatchObject({ text: "SELECT 1;", usage: { inputTokens: 7, outputTokens: 3 }, providerRequestId: "req_test_stream", timing: { totalMs: 160, timeToFirstTextMs: 120 } });
    expect(await execution.opened).toBeNull();
    await execution.settled;
    expect(provider.closedStreams()).toBe(1);
    expect(provider.streamCalls[0]).toMatchObject({ effort: "low", idleTimeoutMs: 2_000 });
  });

  it("completes an empty answer with no deltas and no first-text time", async () => {
    const { execution } = start([{ step: "activity" }, { step: "final", output: testFinalOutput("") }]);
    const steps = await drain(execution);
    expect(steps).toHaveLength(1);
    expect(steps[0]).toMatchObject({ type: "done", response: { text: "", timing: { timeToFirstTextMs: null } } });
  });

  it("never calls the provider for a cancelled request or one without time left", async () => {
    const aborted = new AbortController();
    aborted.abort();
    const cancelled = start([{ step: "final", output: "auto" }], { signal: aborted.signal });
    expect(await cancelled.execution.opened).toMatchObject({ error: { code: "cancelled" }, diagnostic: "caller-aborted-before-start" });
    expect(cancelled.provider.streamCalls).toHaveLength(0);
    const late = start([{ step: "final", output: "auto" }], { timeoutMs: 0 });
    expect(await late.execution.opened).toMatchObject({ error: { code: "timeout" }, diagnostic: "deadline-before-start" });
    expect(late.provider.streamCalls).toHaveLength(0);
  });

  it("reports a failure before the first provider event through opened, as an HTTP-level error", async () => {
    const { execution } = start([{ step: "fail", kind: "rate-limited" }]);
    expect(await execution.opened).toMatchObject({ error: { code: "provider-rate-limited" }, diagnostic: "provider-rate-limited" });
    expect(codeOf((await drain(execution))[0])).toBe("provider-rate-limited");
  });

  it("ends with an error step for a failure after text started, keeping the earlier deltas", async () => {
    const { execution, provider } = start([{ step: "text", text: "partial" }, { step: "fail", kind: "overloaded" }]);
    const steps = await drain(execution);
    expect(steps.map((s) => s.type)).toEqual(["delta", "error"]);
    expect(codeOf(steps[1])).toBe("provider-unavailable");
    await execution.settled;
    expect(provider.closedStreams()).toBe(1);
  });

  it("times out when the provider goes quiet for longer than the idle timeout", async () => {
    const { execution, provider } = start([{ step: "text", text: "a" }, { step: "hang" }], { idleTimeoutMs: 500 });
    const pending = drain(execution);
    await vi.advanceTimersByTimeAsync(499);
    await vi.advanceTimersByTimeAsync(2);
    const steps = await pending;
    expect(steps.map((s) => s.type)).toEqual(["delta", "error"]);
    expect(steps[1]).toMatchObject({ failure: { error: { code: "timeout", message: "The model stopped sending for too long." }, diagnostic: "idle" } });
    await execution.settled;
    expect(provider.closedStreams()).toBe(1);
  });

  it("enforces the overall deadline even while every gap stays under the idle timeout", async () => {
    const script: TestStreamStep[] = Array.from({ length: 20 }, () => ({ step: "text", text: ".", delayMs: 400 }));
    const { execution } = start([...script, { step: "final", output: "auto" }], { timeoutMs: 3_000, idleTimeoutMs: 1_000 });
    const pending = drain(execution);
    await vi.advanceTimersByTimeAsync(3_100);
    const steps = await pending;
    expect(steps.filter((s) => s.type === "delta")).toHaveLength(7);
    expect(steps.at(-1)).toMatchObject({ failure: { error: { code: "timeout" }, diagnostic: "deadline" } });
  });

  it("cancels during generation: the provider is aborted, closed, and the step says cancelled", async () => {
    const { execution, provider } = start([{ step: "text", text: "a" }, { step: "text", text: "b", delayMs: 5_000 }]);
    expect(await execution.next()).toEqual({ type: "delta", text: "a" });
    const next = execution.next();
    execution.cancel();
    expect(codeOf((await next) ?? undefined)).toBe("cancelled");
    expect(await execution.next()).toBeNull();
    await execution.settled;
    expect(provider.streamCalls[0]?.signal.aborted).toBe(true);
    expect(provider.closedStreams()).toBe(1);
  });

  it("follows the caller's signal (a client disconnect) the same way", async () => {
    const caller = new AbortController();
    const { execution } = start([{ step: "text", text: "a" }, { step: "hang" }], { signal: caller.signal });
    expect((await execution.next())?.type).toBe("delta");
    const next = execution.next();
    caller.abort();
    expect(diagnosticOf((await next) ?? undefined)).toBe("caller-aborted");
  });

  it("ends at the deadline even if the provider ignores its signal, and settles only when it finishes", async () => {
    const { execution } = start([{ step: "text", text: "a" }, { step: "ignore-abort", ms: 8_000 }, { step: "final", output: "auto" }], { timeoutMs: 2_000, idleTimeoutMs: 10_000 });
    let settled = false;
    void execution.settled.then(() => {
      settled = true;
    });
    const pending = drain(execution);
    await vi.advanceTimersByTimeAsync(2_001);
    expect(codeOf((await pending).at(-1))).toBe("timeout");
    expect(settled).toBe(false);
    await vi.advanceTimersByTimeAsync(6_000);
    expect(settled).toBe(true);
  });

  it("rejects malformed events, unknown event types, a missing final event and a final text that differs", async () => {
    const cases: [TestStreamStep[], string][] = [
      [[{ step: "raw", value: "not an object" }], "stream-malformed-event"],
      [[{ step: "raw", value: { type: "text", text: 42 } }], "stream-malformed-text"],
      [[{ step: "raw", value: { type: "thinking", text: "secret reasoning" } }], "stream-unknown-event"],
      [[{ step: "text", text: "a" }], "stream-incomplete"],
      [[{ step: "text", text: "a" }, { step: "final", output: testFinalOutput("b") }], "stream-text-mismatch"],
      [[{ step: "final", output: { text: 42 } }], "invalid-output"],
    ];
    for (const [script, diagnostic] of cases) {
      const steps = await drain(start(script).execution);
      expect(diagnosticOf(steps.at(-1)), diagnostic).toBe(diagnostic);
      expect(codeOf(steps.at(-1)), diagnostic).toBe("invalid-provider-response");
    }
  });

  it("caps the total text, independent of the provider", async () => {
    const { execution } = start([{ step: "text", text: "x".repeat(MAX_RESPONSE_TEXT) }, { step: "text", text: "y" }]);
    const steps = await drain(execution);
    expect(diagnosticOf(steps.at(-1))).toBe("stream-too-long");
  });

  it("reports unexpected provider errors without their details", async () => {
    const steps = await drain(start([{ step: "text", text: "a" }, { step: "throw" }]).execution);
    expect(steps.at(-1)).toMatchObject({ failure: { error: { code: "provider-unavailable", message: "The model service is unavailable." }, diagnostic: "provider-unexpected" } });
    expect(JSON.stringify(steps)).not.toContain("internal details");
  });
});
// #endregion

describe("executeStream cleanup without a pending pull (PR #24 review)", () => {
  for (const [name, script, options, advance, diagnostic] of [
    ["the deadline", [{ step: "text", text: "a" }, { step: "text", text: "b", delayMs: 60_000 }], { timeoutMs: 1_000, idleTimeoutMs: 10_000 }, 1_001, "deadline"],
    ["the idle timeout", [{ step: "text", text: "a" }, { step: "hang" }], { timeoutMs: 10_000, idleTimeoutMs: 500 }, 501, "idle"],
  ] as const) {
    it(`closes the provider and settles at ${name} even when nobody is reading`, async () => {
      const { execution, provider } = start(script, options);
      expect(await execution.next()).toEqual({ type: "delta", text: "a" });
      // The consumer stops reading here (a connected but stalled client): no next() is pending.
      let settled = false;
      void execution.settled.then(() => {
        settled = true;
      });
      await vi.advanceTimersByTimeAsync(advance);
      expect(settled).toBe(true);
      expect(provider.closedStreams()).toBe(1);
      // The terminal step is still delivered, exactly once, when the consumer reads again.
      expect(diagnosticOf((await execution.next()) ?? undefined)).toBe(diagnostic);
      expect(await execution.next()).toBeNull();
    });
  }

  it("keeps a stream alive through activity alone (keep-alives during thinking)", async () => {
    const pings: TestStreamStep[] = Array.from({ length: 10 }, () => ({ step: "activity", delayMs: 400 }));
    const { execution } = start([...pings, { step: "text", text: "ok" }, { step: "final", output: "auto" }], { idleTimeoutMs: 1_000 });
    const pending = drain(execution);
    await vi.advanceTimersByTimeAsync(5_000);
    expect((await pending).map((s) => s.type)).toEqual(["delta", "done"]);
  });
});

describe("executeStream when the provider's iterator.return() rejects (final M5 review)", () => {
  /**
   * A provider whose stream yields the given events, then waits until its signal aborts (like the SDK,
   * whose pending read rejects on abort); its return() always rejects.
   */
  function rejectingProvider(events: readonly unknown[]) {
    const state = { returns: 0 };
    const provider: LlmProvider = {
      id: "rejecting-return",
      generate: () => Promise.reject(new Error("not used")),
      stream: (call) => {
        let index = 0;
        const iterator: AsyncIterator<unknown> = {
          next: () =>
            index < events.length
              ? Promise.resolve({ done: false, value: events[index++] })
              : new Promise<IteratorResult<unknown>>((_, reject) => call.signal.addEventListener("abort", () => reject(call.signal.reason), { once: true })),
          return: () => {
            state.returns += 1;
            return Promise.reject(new Error("provider cleanup failed"));
          },
        };
        return { [Symbol.asyncIterator]: () => iterator };
      },
    };
    return { provider, state };
  }
  /** Collects unhandled rejections while `run` executes, after letting pending callbacks fire. */
  async function unhandledDuring(run: () => Promise<void>): Promise<unknown[]> {
    const seen: unknown[] = [];
    const onUnhandled = (reason: unknown) => seen.push(reason);
    process.on("unhandledRejection", onUnhandled);
    try {
      await run();
      for (let i = 0; i < 5; i += 1) await new Promise((resolve) => setImmediate(resolve));
    } finally {
      process.off("unhandledRejection", onUnhandled);
    }
    return seen;
  }
  const run = (provider: LlmProvider, options: { timeoutMs?: number } = {}) => executeStream(request, HAIKU as NonNullable<typeof HAIKU>, new AbortController().signal, { provider, timeoutMs: options.timeoutMs ?? 10_000, idleTimeoutMs: 5_000, now: () => Date.now() });

  beforeEach(() => vi.useRealTimers());

  it("completes, settles and reports nothing unhandled", async () => {
    const { provider, state } = rejectingProvider([{ type: "text", text: "a" }, { type: "final", output: testFinalOutput("a") }]);
    const unhandled = await unhandledDuring(async () => {
      const execution = run(provider);
      expect((await drain(execution)).map((s) => s.type)).toEqual(["delta", "done"]);
      await execution.settled;
    });
    expect(unhandled).toEqual([]);
    expect(state.returns).toBe(1);
  });

  it("cancels mid-stream, settles once however often cancel is called, and reports nothing unhandled", async () => {
    const { provider, state } = rejectingProvider([{ type: "text", text: "a" }]);
    const unhandled = await unhandledDuring(async () => {
      const execution = run(provider);
      expect(await execution.next()).toEqual({ type: "delta", text: "a" });
      execution.cancel();
      execution.cancel();
      expect(diagnosticOf((await execution.next()) ?? undefined)).toBe("caller-aborted");
      await execution.settled;
    });
    expect(unhandled).toEqual([]);
    expect(state.returns).toBe(1);
  });

  it("still ends at the deadline, settles and reports nothing unhandled", async () => {
    const { provider, state } = rejectingProvider([{ type: "text", text: "a" }]);
    const unhandled = await unhandledDuring(async () => {
      const execution = run(provider, { timeoutMs: 50 });
      const steps = await drain(execution);
      expect(diagnosticOf(steps.at(-1))).toBe("deadline");
      await execution.settled;
    });
    expect(unhandled).toEqual([]);
    expect(state.returns).toBe(1);
  });
});
