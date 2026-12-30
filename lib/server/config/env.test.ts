import { createHash, randomBytes } from "node:crypto";
import { describe, expect, it } from "vitest";
import { DEFAULT_POLICY, executionLimits } from "../../llm/policy";
import { parseServerConfig, type Env } from "./env";

const TEST_CODE = "test-access-code-0123456789abcdef";
const secret = randomBytes(32).toString("base64url");
const hash = createHash("sha256").update(TEST_CODE).digest("hex");
const base: Env = { LLM_ENABLED: "true", LLM_SESSION_KEYS: `k1:${secret}`, LLM_ACCESS_CODES: `alice:${hash}` };

// #region tests-server-config
describe("server configuration", () => {
  it("is disabled unless LLM_ENABLED is exactly true", () => {
    for (const value of [undefined, "", "1", "TRUE", "yes", " true"]) expect(parseServerConfig({ ...base, LLM_ENABLED: value })).toEqual({ enabled: false, reason: "disabled", problems: [] });
  });

  it("enables with complete security settings and safe defaults", () => {
    const r = parseServerConfig(base);
    expect(r.enabled).toBe(true);
    if (!r.enabled) return;
    expect(r.config.sessionKeys.map((k) => k.id)).toEqual(["k1"]);
    expect(r.config.accessCodes.map((c) => c.id)).toEqual(["alice"]);
    expect(r.config).toMatchObject({ sessionTtlSeconds: 7_200, maxBodyBytes: 131_072, instanceRequestsPerMinute: 60, accessAttemptsPerMinute: 5, sessionsValidAfter: 0, uploadTimeoutMs: 10_000 });
    expect(r.config.policy).toEqual({ ...DEFAULT_POLICY, enabled: true, streamingEnabled: false });
    expect(r.config.provider).toBeNull();
  });

  it("fails closed when security settings are missing or malformed, naming variables but never values", () => {
    const missing = parseServerConfig({ LLM_ENABLED: "true" });
    expect(missing).toMatchObject({ enabled: false, reason: "misconfigured" });
    const weak = parseServerConfig({ ...base, LLM_SESSION_KEYS: "k1:c2hvcnQ" });
    expect(weak).toMatchObject({ enabled: false, reason: "misconfigured" });
    const badCode = parseServerConfig({ ...base, LLM_ACCESS_CODES: "alice:plaintext-code" });
    expect(badCode).toMatchObject({ enabled: false, reason: "misconfigured" });
    for (const r of [missing, weak, badCode]) {
      if (r.enabled) continue;
      const text = r.problems.join(" ");
      expect(text).not.toContain(secret);
      expect(text).not.toContain("plaintext-code");
      expect(text).not.toContain("c2hvcnQ");
    }
  });

  it("rejects duplicate ids, bad origins, out-of-range numbers and unsafe policies", () => {
    const cases: Env[] = [
      { ...base, LLM_SESSION_KEYS: `k1:${secret},k1:${secret}` },
      { ...base, LLM_ACCESS_CODES: `alice:${hash},alice:${hash}` },
      { ...base, LLM_ALLOWED_ORIGINS: "http://example.com" },
      { ...base, LLM_ALLOWED_ORIGINS: "https://example.com/path" },
      { ...base, LLM_SESSION_TTL_SECONDS: "60" },
      { ...base, LLM_MAX_BODY_BYTES: "10000000" },
      { ...base, LLM_REQUESTS_PER_MINUTE: "abc" },
      { ...base, LLM_MAX_OUTPUT_TOKENS: "999999" },
      { ...base, LLM_ALLOWED_MODELS: "gpt-unknown" },
      { ...base, LLM_ALLOWED_EFFORT: "turbo" },
      { ...base, LLM_ALLOWED_EFFORT: "low,LOW" },
      { ...base, LLM_SESSIONS_VALID_AFTER: "yesterday" },
      { ...base, LLM_UPLOAD_TIMEOUT_MS: "500" },
      // The request deadline must end before the platform's 60 s limit for the route.
      { ...base, LLM_REQUEST_TIMEOUT_MS: "56000" },
    ];
    for (const env of cases) expect(parseServerConfig(env).enabled, JSON.stringify(Object.keys(env))).toBe(false);
  });

  it("drops revoked codes and keeps the newest key first for signing", () => {
    const second = randomBytes(32).toString("base64url");
    const r = parseServerConfig({ ...base, LLM_SESSION_KEYS: `k2:${second},k1:${secret}`, LLM_ACCESS_CODES: `alice:${hash},bob:${hash}:4102444800`, LLM_REVOKED_CODE_IDS: "alice" });
    expect(r.enabled).toBe(true);
    if (!r.enabled) return;
    expect(r.config.sessionKeys.map((k) => k.id)).toEqual(["k2", "k1"]);
    expect(r.config.accessCodes.map((c) => [c.id, c.expiresAt])).toEqual([["bob", 4102444800]]);
  });

  it("selects a provider only explicitly, checks its key's shape and never reveals it", () => {
    const KEY = "sk-ant-test-0000000000000000000000000000";
    const none = parseServerConfig({ ...base, ANTHROPIC_API_KEY: KEY });
    expect(none.enabled && none.config.provider).toBeNull();
    const anthropic = parseServerConfig({ ...base, LLM_PROVIDER: "anthropic", ANTHROPIC_API_KEY: KEY });
    expect(anthropic.enabled && anthropic.config.provider).toEqual({ id: "anthropic", apiKey: KEY });
    for (const env of [
      { LLM_PROVIDER: "anthropic" },
      { LLM_PROVIDER: "anthropic", ANTHROPIC_API_KEY: "short" },
      { LLM_PROVIDER: "anthropic", ANTHROPIC_API_KEY: `${KEY} ` },
      { LLM_PROVIDER: "openai", ANTHROPIC_API_KEY: KEY },
      // The SDK would merge these into every request, and they can replace the key (PR #19 review).
      { LLM_PROVIDER: "anthropic", ANTHROPIC_API_KEY: KEY, ANTHROPIC_CUSTOM_HEADERS: "x-api-key: sk-ant-other" },
    ]) {
      const r = parseServerConfig({ ...base, ...env });
      expect(r).toMatchObject({ enabled: false, reason: "misconfigured" });
      if (!r.enabled) expect(r.problems.join(" ")).not.toContain("sk-ant");
    }
  });

  it("never executes on a preview deployment, whatever else is set", () => {
    expect(parseServerConfig({ ...base, LLM_PROVIDER: "anthropic", ANTHROPIC_API_KEY: "sk-ant-test-0000000000000000000000000000", VERCEL_ENV: "preview" })).toEqual({ enabled: false, reason: "disabled", problems: [] });
    expect(parseServerConfig({ ...base, VERCEL_ENV: "production" }).enabled).toBe(true);
  });

  it("never enables streaming in M3", () => {
    const r = parseServerConfig({ ...base, LLM_STREAMING: "true" });
    expect(r.enabled && r.config.policy.streamingEnabled).toBe(false);
  });
});
// #endregion

describe("effort allowlist (LLM_ALLOWED_EFFORT)", () => {
  it("narrows the effort levels, keeps the default list when empty, and names the variable when invalid", () => {
    const policyOf = (value: string | undefined) => {
      const r = parseServerConfig({ ...base, LLM_ALLOWED_EFFORT: value });
      return r.enabled ? r.config.policy.allowedEffort : r.problems;
    };
    expect(policyOf("low")).toEqual(["low"]);
    expect(policyOf(" low , high ")).toEqual(["low", "high"]);
    expect(policyOf(undefined)).toEqual(DEFAULT_POLICY.allowedEffort);
    expect(policyOf("")).toEqual(DEFAULT_POLICY.allowedEffort);
    expect(policyOf("low,turbo")).toContain("LLM_ALLOWED_EFFORT may only list low, medium, high, xhigh, max.");
  });

  it("accepts the proposed M4B activation configuration", () => {
    const r = parseServerConfig({ ...base, LLM_ALLOWED_MODELS: "claude-haiku-5-5", LLM_ALLOWED_EFFORT: "low", LLM_MAX_OUTPUT_TOKENS: "512", LLM_REQUESTS_PER_MINUTE: "5", LLM_BURST: "2", LLM_INSTANCE_REQUESTS_PER_MINUTE: "20", LLM_MAX_CONCURRENT_PER_SESSION: "1", LLM_SESSION_TTL_SECONDS: "7200" });
    expect(r.enabled).toBe(true);
    if (!r.enabled) return;
    expect(r.config.policy).toMatchObject({ allowedModels: ["claude-haiku-5-5"], defaultModel: "claude-haiku-5-5", allowedEffort: ["low"], maxOutputTokens: 512, requestsPerMinute: 5, burst: 2, maxConcurrentPerSession: 1, streamingEnabled: false });
    expect(r.config).toMatchObject({ instanceRequestsPerMinute: 20, sessionTtlSeconds: 7_200 });
  });
});

describe("streaming configuration (M5)", () => {
  const policy = (env: Env) => {
    const r = parseServerConfig({ ...base, ...env });
    return r.enabled ? r.config.policy : null;
  };

  it("is off unless LLM_STREAMING_ENABLED is exactly true", () => {
    expect(policy({})?.streamingEnabled).toBe(false);
    for (const value of ["", "1", "TRUE", "yes", " true"]) expect(policy({ LLM_STREAMING_ENABLED: value })?.streamingEnabled, value).toBe(false);
    expect(policy({ LLM_STREAMING_ENABLED: "true" })?.streamingEnabled).toBe(true);
  });

  it("bounds the stream idle timeout and keeps it within the request deadline", () => {
    expect(policy({})?.streamIdleTimeoutMs).toBe(15_000);
    expect(policy({ LLM_STREAM_IDLE_TIMEOUT_MS: "5000" })?.streamIdleTimeoutMs).toBe(5_000);
    expect(policy({ LLM_STREAM_IDLE_TIMEOUT_MS: "40000", LLM_REQUEST_TIMEOUT_MS: "20000" })?.streamIdleTimeoutMs).toBe(20_000);
    for (const value of ["500", "60000", "soon"]) expect(parseServerConfig({ ...base, LLM_STREAM_IDLE_TIMEOUT_MS: value }).enabled, value).toBe(false);
  });

  it("publishes the capability as a plain flag, and nothing while execution is off", () => {
    const on = parseServerConfig({ ...base, LLM_STREAMING_ENABLED: "true" });
    expect(on.enabled && executionLimits(on.config.policy).streaming).toBe(true);
    expect(parseServerConfig({ ...base, LLM_ENABLED: "false", LLM_STREAMING_ENABLED: "true" })).toEqual({ enabled: false, reason: "disabled", problems: [] });
  });
});
