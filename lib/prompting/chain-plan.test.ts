import { describe, expect, it } from "vitest";
import { ACADEMY_ALL_SEQUENTIAL, CHAIN_PRESETS } from "../../content/prompt-engineering/techniques-presets";
import { allSteps, countCalls, hypotheticalLatency, MAX_REFINE_ATTEMPTS, selectRoute, validateChain, type ChainStep, type RouteStep } from "./chain-plan";

const preset = (id: (typeof CHAIN_PRESETS)[number]["id"]): ChainStep => {
  const found = CHAIN_PRESETS.find((p) => p.id === id);
  if (!found) throw new Error(id);
  return found.plan;
};
const call = (id: string, ms = 100): ChainStep => ({ kind: "call", id, label: id, hypotheticalMs: ms });

describe("chain plans: presets", () => {
  it("are valid", () => {
    for (const p of CHAIN_PRESETS) expect(validateChain(p.plan), p.id).toEqual([]);
    expect(validateChain(ACADEMY_ALL_SEQUENTIAL)).toEqual([]);
  });

  it("count calls: parallel saves time, not requests", () => {
    expect(countCalls(preset("sequential"))).toEqual({ min: 2, max: 2 });
    expect(countCalls(preset("parallel"))).toEqual({ min: 4, max: 4 });
    expect(countCalls(ACADEMY_ALL_SEQUENTIAL)).toEqual({ min: 4, max: 4 });
  });

  it("latency: a sequence sums, a parallel group takes its slowest branch", () => {
    expect(hypotheticalLatency(ACADEMY_ALL_SEQUENTIAL)).toEqual({ min: 4400, max: 4400 });
    expect(hypotheticalLatency(preset("parallel"))).toEqual({ min: 2300, max: 2300 });
  });

  it("route: the classifier call plus the cheapest or dearest option, where the fallback makes no call", () => {
    expect(countCalls(preset("route"))).toEqual({ min: 1, max: 2 });
    expect(hypotheticalLatency(preset("route"))).toEqual({ min: 600, max: 1700 });
  });

  it("refine: maxAttempts counts total attempts, the first included", () => {
    expect(countCalls(preset("refine"))).toEqual({ min: 1, max: 3 });
    expect(hypotheticalLatency(preset("refine"))).toEqual({ min: 1300, max: 3900 });
  });
});

describe("chain plans: validation", () => {
  it("reports empty sequences, empty parallel groups and routes with no branches", () => {
    const codes = (step: ChainStep) => validateChain(step).map((i) => i.code);
    expect(codes({ kind: "sequence", id: "s", steps: [] })).toEqual(["empty-sequence"]);
    expect(codes({ kind: "parallel", id: "p", branches: [] })).toEqual(["empty-parallel"]);
    expect(codes({ kind: "parallel", id: "p", branches: [call("a")] })).toEqual(["single-branch"]);
    expect(codes({ kind: "route", id: "r", decidedBy: { kind: "code", description: "label check" }, branches: [], fallback: null })).toEqual(["no-routes"]);
  });

  it("reports repeated ids, repeated route labels and invalid durations", () => {
    const route: RouteStep = { kind: "route", id: "r", decidedBy: { kind: "code", description: "x" }, branches: [{ when: "Fees", step: call("a") }, { when: " fees", step: call("b") }], fallback: null };
    expect(validateChain(route).map((i) => i.code)).toEqual(["duplicate-route"]);
    expect(validateChain({ kind: "sequence", id: "s", steps: [call("a"), call("a")] }).map((i) => i.code)).toEqual(["duplicate-id"]);
    expect(validateChain(call("a", -1)).map((i) => i.code)).toEqual(["invalid-duration"]);
    expect(validateChain(call("a", Number.NaN)).map((i) => i.code)).toEqual(["invalid-duration"]);
  });

  it("requires a whole-number attempt limit from 1 to the course maximum", () => {
    const refine = (maxAttempts: number): ChainStep => ({ kind: "refine", id: "r", body: call("a"), check: "x", maxAttempts });
    for (const bad of [0, -1, 1.5, MAX_REFINE_ATTEMPTS + 1, Number.POSITIVE_INFINITY]) expect(validateChain(refine(bad)).map((i) => i.code), String(bad)).toEqual(["invalid-attempts"]);
    expect(validateChain(refine(1))).toEqual([]);
    expect(countCalls(refine(1))).toEqual({ min: 1, max: 1 });
  });

  it("walks every step, including a route's decision call and fallback", () => {
    const route: ChainStep = { kind: "route", id: "r", decidedBy: { kind: "call", id: "c", label: "c", hypotheticalMs: 1 }, branches: [{ when: "x", step: call("a") }], fallback: call("f") };
    expect(allSteps(route).map((s) => s.id)).toEqual(["r", "c", "a", "f"]);
    expect(countCalls(route)).toEqual({ min: 2, max: 2 });
  });

  it("selects a route by label, or null for the fallback", () => {
    const route = preset("route");
    if (route.kind !== "route") throw new Error("expected a route");
    expect(selectRoute(route, " Injury ")?.when).toBe("injury");
    expect(selectRoute(route, "kit order")).toBeNull();
  });
});
