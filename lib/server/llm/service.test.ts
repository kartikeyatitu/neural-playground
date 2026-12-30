import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { LlmRequest } from "../../llm/contract";
import { findModel } from "../../llm/models";
import { ProviderError, type LlmProvider } from "./provider";
import { executeGeneration, normalizeProviderOutput } from "./service";
import { createTestProvider, TEST_OUTPUT_PREFIX, type TestScenario } from "./test-provider";

const request: LlmRequest = { model: "claude-haiku-5-5", messages: [{ role: "user", content: "hi" }], settings: { maxOutputTokens: 100 }, stream: false };
const model = findModel("claude-haiku-5-5");
if (!model) throw new Error("missing model");
const run = (scenario: TestScenario, signal = new AbortController().signal, timeoutMs = 1_000) => {
  const provider = createTestProvider(scenario);
  return { provider, execution: executeGeneration(request, model, signal, { provider, timeoutMs, now: () => Date.now() }) };
};

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

// #region tests-service
describe("LLM service", () => {
  it("returns a normalized response with the measured duration, and the effective effort reaches the provider", async () => {
    const { provider, execution } = run({ kind: "success", delayMs: 120 });
    await vi.advanceTimersByTimeAsync(120);
    const result = await execution.result;
    expect(result).toMatchObject({ ok: true, response: { model: "test-provider", stopReason: "end", timing: { totalMs: 120, timeToFirstTextMs: null }, usage: { inputTokens: null } } });
    if (result.ok) expect(result.response.text.startsWith(TEST_OUTPUT_PREFIX)).toBe(true);
    expect(provider.calls[0]?.effort).toBe("medium");
  });

  it("maps provider failures to contract errors without leaking details", async () => {
    for (const [scenario, code, diagnostic] of [
      [{ kind: "provider-error", error: "rejected" }, "provider-rejected", "provider-rejected"],
      [{ kind: "provider-error", error: "unavailable" }, "provider-unavailable", "provider-unavailable"],
      [{ kind: "unexpected-error" }, "provider-unavailable", "provider-unexpected"],
      [{ kind: "invalid-response" }, "invalid-provider-response", "invalid-output"],
    ] as const) {
      const result = await run(scenario).execution.result;
      expect(result).toMatchObject({ ok: false, error: { code }, diagnostic });
      expect(JSON.stringify(result)).not.toContain("internal details");
    }
  });

  it("times out at the deadline and stops a provider that honours the signal", async () => {
    const { execution } = run({ kind: "hang" }, new AbortController().signal, 500);
    const outcome = vi.fn();
    void execution.result.then(outcome);
    await vi.advanceTimersByTimeAsync(499);
    expect(outcome).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    expect(outcome).toHaveBeenCalledWith(expect.objectContaining({ ok: false, error: expect.objectContaining({ code: "timeout" }) }));
    await expect(execution.settled).resolves.toBeUndefined();
  });

  it("answers at the deadline even when the provider ignores cancellation, and reports when its work really ends", async () => {
    const { execution } = run({ kind: "ignores-cancellation", delayMs: 3_000 }, new AbortController().signal, 500);
    const settled = vi.fn();
    void execution.settled.then(settled);
    await vi.advanceTimersByTimeAsync(500);
    expect(await execution.result).toMatchObject({ ok: false, error: { code: "timeout" } });
    expect(settled).not.toHaveBeenCalled(); // the work is still running: capacity must stay held
    await vi.advanceTimersByTimeAsync(2_500);
    expect(settled).toHaveBeenCalled(); // the late answer is discarded
  });

  it("never invokes the provider for a request that is already cancelled (M3 review 6.1)", async () => {
    const before = new AbortController();
    before.abort();
    const { provider, execution } = run({ kind: "success" }, before.signal);
    expect(await execution.result).toMatchObject({ ok: false, error: { code: "cancelled" }, diagnostic: "caller-aborted-before-start" });
    await execution.settled;
    await vi.advanceTimersByTimeAsync(0);
    expect(provider.calls).toHaveLength(0);
    expect(vi.getTimerCount()).toBe(0); // no deadline timer left behind
  });

  it("never invokes the provider when the abort arrives while the call is queued", async () => {
    const controller = new AbortController();
    const { provider, execution } = run({ kind: "success" }, controller.signal);
    controller.abort(); // same tick: the provider call is scheduled but has not started
    expect(await execution.result).toMatchObject({ ok: false, error: { code: "cancelled" }, diagnostic: "caller-aborted-before-start" });
    await execution.settled;
    expect(provider.calls).toHaveLength(0);
  });

  it("refuses to start without budget, and gives the provider only the time that is left", async () => {
    const none = run({ kind: "success" }, new AbortController().signal, 0);
    expect(await none.execution.result).toMatchObject({ ok: false, error: { code: "timeout" }, diagnostic: "deadline-before-start" });
    expect(none.provider.calls).toHaveLength(0);
    const some = run({ kind: "success" }, new AbortController().signal, 750);
    await some.execution.result;
    expect(some.provider.calls[0]?.timeoutMs).toBe(750);
  });

  it("cancels when the caller aborts during the call", async () => {
    const during = new AbortController();
    const { execution } = run({ kind: "success", delayMs: 300 }, during.signal);
    await vi.advanceTimersByTimeAsync(100);
    during.abort();
    expect(await execution.result).toMatchObject({ ok: false, error: { code: "cancelled" } });
  });
});

describe("provider failure categories", () => {
  const failing = (error: unknown): LlmProvider => ({
    id: "failing",
    stream: () => {
      throw error;
    },
    generate: async () => {
      throw error;
    },
  });
  const outcome = (error: unknown) => executeGeneration(request, model, new AbortController().signal, { provider: failing(error), timeoutMs: 1_000, now: () => Date.now() }).result;

  it("maps each category to a contract error with fixed wording and the right retry advice", async () => {
    const cases: [ProviderError, string, boolean][] = [
      [new ProviderError("rejected", "x"), "provider-rejected", false],
      [new ProviderError("auth", "x"), "provider-unavailable", false],
      [new ProviderError("account", "x"), "provider-unavailable", false],
      [new ProviderError("rate-limited", "x", { retryAfterMs: 7_000 }), "provider-rate-limited", true],
      [new ProviderError("overloaded", "x"), "provider-unavailable", true],
      [new ProviderError("unavailable", "x"), "provider-unavailable", true],
      [new ProviderError("timeout", "x"), "timeout", true],
      [new ProviderError("cancelled", "x"), "cancelled", false],
      [new ProviderError("invalid-response", "x"), "invalid-provider-response", false],
    ];
    for (const [error, code, retryable] of cases) {
      const result = await outcome(error);
      expect(result, error.kind).toMatchObject({ ok: false, error: { code, retryable }, diagnostic: `provider-${error.kind}` });
    }
    expect(await outcome(new ProviderError("rate-limited", "x", { retryAfterMs: 7_000 }))).toMatchObject({ error: { retryAfterMs: 7_000 } });
  });

  it("keeps the provider request id for logs but never the provider's own message", async () => {
    const result = await outcome(new ProviderError("account", "upstream said: workspace spend limit reached for key sk-ant-...", { providerRequestId: "req_42" }));
    expect(result).toMatchObject({ ok: false, providerRequestId: "req_42" });
    if (!result.ok) expect(JSON.stringify(result.error)).not.toMatch(/upstream|sk-ant|spend/);
  });
});

describe("provider output validation", () => {
  const good = { model: "m", text: "t", stopReason: "end", usage: { inputTokens: 1, outputTokens: 2, cacheReadInputTokens: null, cacheWriteInputTokens: 0 }, providerRequestId: "req_1" };
  it("accepts well-formed output and uses the measured time, not the provider's", () => {
    expect(normalizeProviderOutput({ ...good, timing: { totalMs: 1 } }, 42)).toMatchObject({ timing: { totalMs: 42 } });
  });
  it("rejects malformed output", () => {
    const bad: unknown[] = [null, [], "text", { ...good, text: 1 }, { ...good, stopReason: "done" }, { ...good, model: "" }, { ...good, usage: { ...good.usage, inputTokens: -1 } }, { ...good, usage: { ...good.usage, outputTokens: 1.5 } }, { ...good, usage: null }, { ...good, providerRequestId: 7 }, { ...good, text: "\ud800" }, { ...good, text: "x".repeat(1_000_001) }];
    for (const raw of bad) expect(normalizeProviderOutput(raw, 1)).toBeNull();
  });
});
// #endregion
