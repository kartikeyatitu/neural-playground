import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { LlmRequest } from "../../llm/contract";
import { findModel } from "../../llm/models";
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
    expect(result).toMatchObject({ ok: true, response: { model: "test-provider", stopReason: "end", timing: { totalMs: 120, timeToFirstTokenMs: null }, usage: { inputTokens: null } } });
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

  it("cancels when the caller aborts, before or during the call", async () => {
    const before = new AbortController();
    before.abort();
    expect(await run({ kind: "success" }, before.signal).execution.result).toMatchObject({ ok: false, error: { code: "cancelled" } });
    const during = new AbortController();
    const { execution } = run({ kind: "success", delayMs: 300 }, during.signal);
    await vi.advanceTimersByTimeAsync(100);
    during.abort();
    expect(await execution.result).toMatchObject({ ok: false, error: { code: "cancelled" } });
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
