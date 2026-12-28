import { describe, expect, it } from "vitest";
import type { LlmRequest } from "./contract";
import { findModel, MODEL_REGISTRY, settingControls, worstCaseCostUsd } from "./models";
import { checkPolicy, codePointLength, DEFAULT_POLICY, effectiveEffort, executionLimits, limiterConfigs, policyWithLimits, POLICY_CEILINGS, validatePolicy, type RequestPolicy } from "./policy";

const on: RequestPolicy = { ...DEFAULT_POLICY, enabled: true };
const request = (over: Partial<LlmRequest> = {}): LlmRequest => ({ model: "claude-haiku-5-5", messages: [{ role: "user", content: "hi" }], settings: { maxOutputTokens: 100 }, stream: false, ...over });
const paths = (r: ReturnType<typeof checkPolicy>) => (r.allowed ? [] : r.errors.map((e) => e.path));

// #region tests-policy
describe("model capability registry", () => {
  it("records verified facts for the economy and balanced models", () => {
    expect(MODEL_REGISTRY.map((m) => [m.id, m.tier])).toEqual([
      ["claude-haiku-5-5", "economy"],
      ["claude-sonnet-5-6", "balanced"],
    ]);
    for (const m of MODEL_REGISTRY) {
      expect(m.sampling).toEqual([]);
      expect(m.assistantPrefill).toBe(false);
      expect(m.verified.sources.length).toBeGreaterThan(0);
      expect(m.verified.on).toMatch(/^\d{4}-\d{2}-\d{2}$/);
    }
  });

  it("looks models up by exact id only", () => {
    expect(findModel("claude-haiku-5-5")?.displayName).toBe("Claude Haiku 5.5");
    expect(findModel("Claude-Haiku-5-5")).toBeNull();
    expect(findModel("toString")).toBeNull();
  });

  it("lists settings for the Studio, explaining unavailable ones", () => {
    const haiku = findModel("claude-haiku-5-5");
    if (!haiku) throw new Error("missing model");
    expect(settingControls(haiku).map((c) => [c.setting, c.available])).toEqual([
      ["maxOutputTokens", true],
      ["effort", true],
      ["temperature", false],
      ["topP", false],
      ["topK", false],
    ]);
    expect(settingControls(haiku)[2]?.reason).toBe("Claude Haiku 5.5 does not accept temperature.");
  });

  it("computes a worst-case list-price cost by tier", () => {
    const haiku = findModel("claude-haiku-5-5");
    if (!haiku) throw new Error("missing model");
    // 20,000 input and 2,048 output tokens in the ≤100K tier: 0.002 + 0.001024.
    expect(worstCaseCostUsd(haiku, 20_000, 2_048)).toBeCloseTo(0.003024, 9);
    expect(worstCaseCostUsd(haiku, 200_000, 0)).toBeCloseTo(0.1, 9);
  });
});

describe("validatePolicy", () => {
  it("accepts the default policy", () => {
    expect(validatePolicy(DEFAULT_POLICY)).toEqual([]);
  });

  it("rejects models outside the registry, a default outside the allowlist, and unknown effort", () => {
    const problems = validatePolicy({ ...DEFAULT_POLICY, allowedModels: ["claude-haiku-5-5", "made-up"], defaultModel: "claude-sonnet-5-6", allowedEffort: ["low", "turbo" as "low"] });
    expect(problems).toEqual([
      'allowedModels contains "made-up", which is not in the capability registry.',
      "defaultModel must be one of allowedModels.",
      'allowedEffort contains an unknown level "turbo".',
    ]);
    expect(validatePolicy({ ...DEFAULT_POLICY, allowedModels: [] })).toContain("allowedModels must list at least one model.");
  });

  it("enforces hard ceilings and relationships between limits", () => {
    expect(validatePolicy({ ...DEFAULT_POLICY, maxOutputTokens: POLICY_CEILINGS.maxOutputTokens + 1 })).toHaveLength(1);
    expect(validatePolicy({ ...DEFAULT_POLICY, maxProviderRetries: 3 })).toHaveLength(1);
    expect(validatePolicy({ ...DEFAULT_POLICY, maxMessageCharacters: DEFAULT_POLICY.maxInputCharacters + 1 })).toHaveLength(1);
    expect(validatePolicy({ ...DEFAULT_POLICY, burst: DEFAULT_POLICY.requestsPerMinute + 1 })).toHaveLength(1);
    expect(validatePolicy({ ...DEFAULT_POLICY, streamIdleTimeoutMs: DEFAULT_POLICY.requestTimeoutMs + 1 })).toHaveLength(1);
    expect(validatePolicy({ ...DEFAULT_POLICY, maxConcurrentPerInstance: 0 })).toHaveLength(1);
    for (const bad of [Number.NaN, 1.5, -1, Number.POSITIVE_INFINITY]) expect(validatePolicy({ ...DEFAULT_POLICY, requestsPerMinute: bad })).not.toEqual([]);
  });

  it("derives limiter settings from the policy, with leases outliving the request deadline", () => {
    expect(limiterConfigs(DEFAULT_POLICY)).toEqual({
      rate: { capacity: 3, refillPerMinute: 10, maxKeys: 1_000, maxKeyLength: 128 },
      concurrency: { perKey: 1, total: 8, leaseMs: 35_000 },
    });
  });
});

describe("checkPolicy", () => {
  it("refuses everything while disabled, revealing nothing else", () => {
    expect(checkPolicy(request({ model: "unknown" }), DEFAULT_POLICY)).toEqual({ allowed: false, disabled: true, errors: [{ path: "", message: "Model execution is turned off." }] });
  });

  it("allows a request inside every limit", () => {
    expect(checkPolicy(request(), on)).toEqual({ allowed: true });
  });

  it("enforces the allowlist even for registry models", () => {
    expect(paths(checkPolicy(request({ model: "claude-sonnet-5-6" }), { ...on, allowedModels: ["claude-haiku-5-5"] }))).toEqual(["model"]);
  });

  it("counts characters as code points, at the exact boundary", () => {
    const tight = { ...on, maxInputCharacters: 10, maxMessageCharacters: 10 };
    expect(checkPolicy(request({ messages: [{ role: "user", content: "😀".repeat(10) }] }), tight)).toEqual({ allowed: true });
    expect(paths(checkPolicy(request({ messages: [{ role: "user", content: "😀".repeat(11) }] }), tight))).toEqual(["messages[0].content", "messages"]);
    expect(paths(checkPolicy(request({ system: "123456", messages: [{ role: "user", content: "12345" }] }), tight))).toEqual(["messages"]);
  });

  it("bounds messages, output tokens, effort and streaming", () => {
    const messages = Array.from({ length: 21 }, (_, i) => ({ role: i % 2 === 0 ? ("user" as const) : ("assistant" as const), content: "x" }));
    expect(paths(checkPolicy(request({ messages }), on))).toEqual(["messages"]);
    expect(paths(checkPolicy(request({ settings: { maxOutputTokens: 2_048 } }), on))).toEqual([]);
    expect(paths(checkPolicy(request({ settings: { maxOutputTokens: 2_049 } }), on))).toEqual(["settings.maxOutputTokens"]);
    expect(paths(checkPolicy(request({ settings: { maxOutputTokens: 10, effort: "max" } }), on))).toEqual(["settings.effort"]);
    expect(paths(checkPolicy(request({ stream: true }), on))).toEqual(["stream"]);
    expect(checkPolicy(request({ stream: true }), { ...on, streamingEnabled: true })).toEqual({ allowed: true });
  });

  it("checks the effective effort, so an omitted setting cannot select a withheld default (review fix)", () => {
    const noMedium = { ...on, allowedEffort: ["low", "high"] as const };
    const omitted = checkPolicy(request(), noMedium);
    expect(omitted).toEqual({ allowed: false, disabled: false, errors: [{ path: "settings.effort", message: 'Claude Haiku 5.5\'s default effort "medium" is not allowed here; choose low, high.' }] });
    expect(checkPolicy(request({ settings: { maxOutputTokens: 10, effort: "low" } }), noMedium)).toEqual({ allowed: true });
    expect(checkPolicy(request(), on)).toEqual({ allowed: true });
  });

  it("resolves the effective effort from the request or the model default", () => {
    const haiku = findModel("claude-haiku-5-5");
    if (!haiku) throw new Error("missing model");
    expect(effectiveEffort(request(), haiku)).toBe("medium");
    expect(effectiveEffort(request({ settings: { maxOutputTokens: 1, effort: "high" } }), haiku)).toBe("high");
    expect(effectiveEffort(request(), { ...haiku, effort: null })).toBeUndefined();
  });

  it("counts code points like Array.from, including unpaired surrogates", () => {
    for (const text of ["", "abc", "😀", "a😀b", "\ud800", "\udc00x", "👨‍👩‍👧"]) expect(codePointLength(text)).toBe(Array.from(text).length);
  });
});
// #endregion

describe("published execution limits", () => {
  it("publish what a request may ask for, and nothing about throttling or the kill switch", () => {
    expect(executionLimits({ ...DEFAULT_POLICY, enabled: true })).toEqual({ allowedModels: ["claude-haiku-5-5", "claude-sonnet-5-6"], defaultModel: "claude-haiku-5-5", allowedEffort: ["low", "medium", "high"], maxOutputTokens: 2_048, maxMessages: 20, maxInputCharacters: 20_000, maxMessageCharacters: 10_000, streaming: false });
  });

  it("apply on top of a base policy, which keeps its own throttling and switch", () => {
    const limits = { ...executionLimits(DEFAULT_POLICY), allowedModels: ["claude-haiku-5-5"], allowedEffort: ["low" as const], maxOutputTokens: 512 };
    const applied = policyWithLimits(DEFAULT_POLICY, { ...limits, requestsPerMinute: 999, enabled: true } as typeof limits);
    expect(applied).toEqual({ ...DEFAULT_POLICY, allowedModels: ["claude-haiku-5-5"], allowedEffort: ["low"], maxOutputTokens: 512 });
    expect(validatePolicy(applied)).toEqual([]);
  });

  it("are refused as a policy when no effort level is allowed", () => {
    expect(validatePolicy({ ...DEFAULT_POLICY, allowedEffort: [] })).toEqual(["allowedEffort must list at least one level."]);
  });
});

describe("streaming policy (M5)", () => {
  it("allows stream: true only when the policy enables streaming and the model supports it", () => {
    const streaming = { ...on, streamingEnabled: true };
    expect(paths(checkPolicy(request({ stream: true }), on))).toEqual(["stream"]);
    expect(checkPolicy(request({ stream: true }), streaming).allowed).toBe(true);
    const noStream = MODEL_REGISTRY.map((m) => (m.id === "claude-haiku-5-5" ? { ...m, streaming: false } : m));
    const refused = checkPolicy(request({ stream: true }), streaming, noStream);
    expect(refused.allowed ? [] : refused.errors).toEqual([{ path: "stream", message: "Claude Haiku 5.5 does not support streaming." }]);
  });
});
