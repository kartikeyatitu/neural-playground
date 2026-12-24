import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ChainError, combineOutputs, runChain, type ChainHandlers } from "./async-chain";
import { countCalls, type CallStep, type ChainStep } from "./chain-plan";
import { createMockModel, type MockReply } from "./mock-model";
import { validateLabel } from "./verify";

const call = (id: string): CallStep => ({ kind: "call", id, label: id, hypotheticalMs: 0 });
const handlers = (script: Readonly<Record<string, readonly MockReply[]>>, extra: Partial<ChainHandlers> = {}) => {
  const mock = createMockModel(script);
  return { mock, h: { model: mock.model, prompt: (step: CallStep, input: string) => `${step.id}: ${input}`, ...extra } };
};
const codeOf = (promise: Promise<unknown>) => promise.then(() => "resolved", (e: unknown) => (e instanceof ChainError ? e.code : "other"));

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

// #region tests-async-chain
describe("runChain with an injected mock model", () => {
  it("passes each step's output to the next step in a sequence", async () => {
    const { mock, h } = handlers({ a: [{ text: "mock A" }], b: [{ text: "mock B" }] });
    const run = await runChain({ kind: "sequence", id: "s", steps: [call("a"), call("b")] }, "start", h);
    expect(run.output).toBe("mock B");
    expect(mock.requests.map((r) => r.prompt)).toEqual(["a: start", "b: mock A"]);
    expect(run.calls).toBe(2);
  });

  it("starts parallel branches together and combines outputs in branch order", async () => {
    const { h } = handlers({ slow: [{ text: "S", delayMs: 500 }], fast: [{ text: "F", delayMs: 300 }] });
    const done = vi.fn();
    void runChain({ kind: "parallel", id: "p", branches: [call("slow"), call("fast")] }, "x", h).then(done);
    await vi.advanceTimersByTimeAsync(499);
    expect(done).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1); // 500 ms in total, not 300 + 500
    expect(done).toHaveBeenCalledWith(expect.objectContaining({ output: combineOutputs(["slow", "fast"], ["S", "F"]) }));
  });

  it("rejects with the failing step and cancels the sibling still running", async () => {
    const { h } = handlers({ ok: [{ text: "late", delayMs: 1000 }], bad: [{ error: "rate limited", delayMs: 100 }] });
    const result = runChain({ kind: "parallel", id: "p", branches: [call("ok"), call("bad")] }, "x", h).catch((e: unknown) => e);
    await vi.advanceTimersByTimeAsync(100);
    const error = await result;
    expect(error).toBeInstanceOf(ChainError);
    expect(error).toMatchObject({ code: "model-failed", stepId: "bad", cause: new Error("rate limited") });
  });

  it("routes by code without a model call, and by a classifier call that is counted", async () => {
    const branches = [{ when: "billing", step: call("billing") }];
    const byCode: ChainStep = { kind: "route", id: "r", decidedBy: { kind: "code", description: "rules" }, branches, fallback: call("other") };
    const a = handlers({ billing: [{ text: "B" }] }, { decide: () => "Billing" });
    expect(await runChain(byCode, "refund", a.h)).toMatchObject({ output: "B", calls: 1 });

    const byModel: ChainStep = { ...byCode, decidedBy: call("classify") };
    const b = handlers({ classify: [{ text: "spam" }], other: [{ text: "O" }] });
    const run = await runChain(byModel, "hi", b.h);
    expect(run).toMatchObject({ output: "O", calls: 2 });
    const range = countCalls(byModel);
    expect(run.calls).toBeGreaterThanOrEqual(range.min);
    expect(run.calls).toBeLessThanOrEqual(range.max);
  });

  it("reports a label with no branch and no fallback", async () => {
    const route: ChainStep = { kind: "route", id: "r", decidedBy: { kind: "code", description: "" }, branches: [{ when: "a", step: call("a") }], fallback: null };
    expect(await codeOf(runChain(route, "x", handlers({}, { decide: () => "b" }).h))).toBe("no-route");
  });

  it("retries a refine body with the check's errors and counts the first attempt in maxAttempts", async () => {
    const checks = { label: (out: string) => validateLabel(out, ["billing", "bug"]) };
    const refine = (maxAttempts: number): ChainStep => ({ kind: "refine", id: "f", body: call("gen"), check: "label", maxAttempts });
    const { mock, h } = handlers({ gen: [{ text: "Billing" }, { text: "billing" }] }, { checks });
    const run = await runChain(refine(3), "ticket", h);
    expect(run).toMatchObject({ output: "billing", calls: 2 });
    expect(mock.requests[1]?.prompt).toContain("The previous output failed validation:");

    const limited = handlers({ gen: [{ text: "Billing" }, { text: "Bug!" }] }, { checks });
    expect(await codeOf(runChain(refine(2), "ticket", limited.h))).toBe("exhausted");
    expect(limited.mock.requests).toHaveLength(2);
  });

  it("stops when the caller aborts", async () => {
    const { h } = handlers({ a: [{ text: "A", delayMs: 1000 }], b: [{ text: "B" }] });
    const controller = new AbortController();
    const result = codeOf(runChain({ kind: "sequence", id: "s", steps: [call("a"), call("b")] }, "x", h, controller.signal));
    await vi.advanceTimersByTimeAsync(10);
    controller.abort(new Error("user cancelled"));
    expect(await result).toBe("aborted");
  });

  it("rejects an invalid plan before making any request", async () => {
    const { mock, h } = handlers({});
    expect(await codeOf(runChain({ kind: "refine", id: "f", body: call("gen"), check: "x", maxAttempts: 0 }, "x", h))).toBe("invalid-plan");
    expect(await codeOf(runChain({ kind: "sequence", id: "s", steps: [] }, "x", h))).toBe("invalid-plan");
    expect(mock.requests).toHaveLength(0);
  });
});
// #endregion

describe("async chain edge cases", () => {
  it("requires the handlers a plan needs", async () => {
    const route: ChainStep = { kind: "route", id: "r", decidedBy: { kind: "code", description: "" }, branches: [{ when: "a", step: call("a") }], fallback: null };
    expect(await codeOf(runChain(route, "x", handlers({}).h))).toBe("missing-handler");
    expect(await codeOf(runChain({ kind: "refine", id: "f", body: call("g"), check: "toString", maxAttempts: 1 }, "x", handlers({ g: [{ text: "t" }] }).h))).toBe("missing-handler");
  });

  it("does not start when the signal is already aborted", async () => {
    const controller = new AbortController();
    controller.abort();
    const { mock, h } = handlers({ a: [{ text: "A" }] });
    expect(await codeOf(runChain(call("a"), "x", h, controller.signal))).toBe("aborted");
    expect(mock.requests).toHaveLength(0);
  });

  it("fails loudly when the script runs out of replies", async () => {
    const { h } = handlers({ a: [{ text: "only one" }] });
    expect(await codeOf(runChain({ kind: "sequence", id: "s", steps: [call("a"), { ...call("a"), id: "a2" }] }, "x", h))).toBe("model-failed");
  });

  it("wraps errors thrown by prompt, decide and check handlers in ChainError (review fix)", async () => {
    const boom = new Error("handler bug");
    const throwing = () => {
      throw boom;
    };
    const route: ChainStep = { kind: "route", id: "r", decidedBy: { kind: "code", description: "" }, branches: [{ when: "a", step: call("a") }], fallback: null };
    const refine: ChainStep = { kind: "refine", id: "f", body: call("g"), check: "c", maxAttempts: 2 };
    const cases: [ChainStep, ReturnType<typeof handlers>, string][] = [
      [call("a"), handlers({ a: [{ text: "A" }] }, { prompt: throwing }), "a"],
      [route, handlers({}, { decide: throwing }), "r"],
      [refine, handlers({ g: [{ text: "out" }] }, { checks: { c: throwing } }), "f"],
    ];
    for (const [plan, { mock, h }, stepId] of cases) {
      const error = await runChain(plan, "x", h).catch((e: unknown) => e);
      expect(error).toBeInstanceOf(ChainError);
      expect(error).toMatchObject({ code: "handler-failed", stepId, cause: boom });
      if (stepId === "a") expect(mock.requests).toHaveLength(0); // a failing prompt never starts a request
    }
  });

  it("calls decide and check handlers with their object as `this` (review fix)", async () => {
    class Router {
      label = "a";
      decide(this: Router) {
        return this.label;
      }
    }
    const router = new Router();
    const route: ChainStep = { kind: "route", id: "r", decidedBy: { kind: "code", description: "" }, branches: [{ when: "a", step: call("a") }], fallback: null };
    const { mock } = handlers({ a: [{ text: "A" }] });
    const viaMethod = { model: mock.model, prompt: (s: CallStep, i: string) => `${s.id}: ${i}`, decide: router.decide.bind(router) };
    expect(await runChain(route, "x", viaMethod)).toMatchObject({ output: "A" });
    // An object whose method relies on `this` (not pre-bound): the executor must call it on the object.
    const unbound = { model: createMockModel({ a: [{ text: "A" }] }).model, prompt: () => "p", label: "a", decide(this: { label: string }) { return this.label; } };
    expect(await runChain(route, "x", unbound)).toMatchObject({ output: "A" });
    const refine: ChainStep = { kind: "refine", id: "f", body: call("g"), check: "c", maxAttempts: 1 };
    // A check that delegates to a sibling check through `this`.
    const checks = {
      strict: (out: string) => (out === "ok" ? { valid: true, errors: [] } : { valid: false, errors: ["not ok"] }),
      c(this: { strict: (out: string) => { valid: boolean; errors: string[] } }, out: string) {
        return this.strict(out.trim());
      },
    };
    const withChecks = handlers({ g: [{ text: " ok " }] }, { checks });
    expect(await runChain(refine, "x", withChecks.h)).toMatchObject({ output: " ok " });
  });

  it("combines outputs under their ids", () => {
    expect(combineOutputs(["x", "y"], ["1", "2"])).toBe("[x]\n1\n\n[y]\n2");
  });
});
