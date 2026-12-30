import { createHash, randomBytes } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { parseServerConfig, type Env } from "../config/env";
import { createLimiterStore } from "../limiter-store";
import type { ExecutionDeps } from "../llm/execution";
import { createTestProvider } from "../llm/test-provider";
import { createSessionHandlers } from "./handlers";

const ORIGIN = "https://playground.example";
const URL_ = `${ORIGIN}/api/llm/session`;
const CODE = "alice-access-code-123456";
const ENV: Env = { LLM_ENABLED: "true", LLM_SESSION_KEYS: `k1:${randomBytes(32).toString("base64url")}`, LLM_ACCESS_CODES: `alice:${createHash("sha256").update(CODE).digest("hex")}` };

function handlers(env: Env = {}, withProvider = true) {
  const deps: ExecutionDeps = { config: () => parseServerConfig({ ...ENV, ...env }), provider: () => (withProvider ? createTestProvider({ kind: "success" }) : null), store: createLimiterStore(), now: () => Date.now(), monotonic: () => Date.now(), requestId: () => "req", log: () => undefined };
  return createSessionHandlers(deps);
}
const signIn = (code: unknown, headers: Record<string, string> = {}) =>
  new Request(URL_, { method: "POST", body: JSON.stringify({ code }), headers: { origin: ORIGIN, "content-type": "application/json", "x-forwarded-for": "203.0.113.9", ...headers } });
const cookieOf = (r: Response) => r.headers.get("set-cookie") ?? "";

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(Date.UTC(2026, 11, 24));
});
afterEach(() => vi.useRealTimers());

// #region tests-session-handlers
describe("/api/llm/session", () => {
  it("reports execution unavailable when disabled or without a provider, and never signed in", async () => {
    for (const h of [handlers({ LLM_ENABLED: "false" }), handlers({}, false)]) {
      expect(await (await h.GET(new Request(URL_))).json()).toEqual({ executionAvailable: false, signedIn: false, limits: null });
      expect((await h.POST(signIn(CODE))).status).toBe(503);
    }
  });

  it("signs in with a valid code and sets a hardened session cookie", async () => {
    const h = handlers();
    const r = await h.POST(signIn(CODE, { "x-forwarded-proto": "https" }));
    expect(r.status).toBe(200);
    expect(await r.json()).toEqual({ signedIn: true, expiresInSeconds: 7_200 });
    const cookie = cookieOf(r);
    expect(cookie).toMatch(/^np_llm_session=v1\.alice\./);
    for (const flag of ["HttpOnly", "SameSite=Strict", "Path=/api/llm", "Max-Age=7200", "Secure"]) expect(cookie).toContain(flag);
    const token = cookie.split(";")[0] ?? "";
    expect(await (await h.GET(new Request(URL_, { headers: { cookie: token } }))).json()).toMatchObject({ executionAvailable: true, signedIn: true });
  });

  it("gives the same answer for every wrong code and never sets a cookie", async () => {
    const h = handlers();
    for (const code of ["wrong-code-0000000000", CODE.toUpperCase(), "short"]) {
      const r = await h.POST(signIn(code));
      expect(r.status).toBe(401);
      expect(cookieOf(r)).toBe("");
      expect(await r.json()).toMatchObject({ error: { code: "unauthenticated", message: "That access code is not valid." } });
    }
  });

  it("limits sign-in attempts per client address (5 per minute by default)", async () => {
    const h = handlers();
    for (let i = 0; i < 5; i += 1) expect((await h.POST(signIn("wrong-code-0000000000"))).status).toBe(401);
    const limited = await h.POST(signIn(CODE));
    expect(limited.status).toBe(429);
    expect(Number(limited.headers.get("retry-after"))).toBeGreaterThan(0);
    expect((await h.POST(signIn(CODE, { "x-forwarded-for": "198.51.100.4" }))).status).toBe(200);
  });

  it("rejects cross-site, non-JSON, oversized and malformed sign-in requests", async () => {
    const h = handlers();
    expect((await h.POST(signIn(CODE, { origin: "https://evil.example" }))).status).toBe(403);
    expect((await h.POST(signIn(CODE, { "content-type": "text/plain" }))).status).toBe(415);
    expect((await h.POST(signIn("x".repeat(2_000)))).status).toBe(413);
    expect((await h.POST(new Request(URL_, { method: "POST", body: JSON.stringify({ code: CODE, admin: true }), headers: { origin: ORIGIN, "content-type": "application/json" } }))).status).toBe(400);
    expect((await h.POST(signIn(123))).status).toBe(400);
  });

  it("signs out by clearing the cookie, same-origin only", async () => {
    const h = handlers();
    const r = await h.DELETE(new Request(URL_, { method: "DELETE", headers: { origin: ORIGIN } }));
    expect(r.status).toBe(200);
    expect(cookieOf(r)).toContain("Max-Age=0");
    expect((await h.DELETE(new Request(URL_, { method: "DELETE", headers: { origin: "https://evil.example" } }))).status).toBe(403);
  });
});
// #endregion

describe("/api/llm/session published limits", () => {
  it("publishes the effective request limits, the same before and after sign-in, and nothing secret", async () => {
    const h = handlers({ LLM_ALLOWED_MODELS: "claude-haiku-5-5", LLM_ALLOWED_EFFORT: "low", LLM_MAX_OUTPUT_TOKENS: "512", LLM_REQUESTS_PER_MINUTE: "5", LLM_BURST: "2" });
    const limits = { allowedModels: ["claude-haiku-5-5"], defaultModel: "claude-haiku-5-5", allowedEffort: ["low"], maxOutputTokens: 512, maxMessages: 20, maxInputCharacters: 20_000, maxMessageCharacters: 10_000, streaming: false };
    const anonymous = await (await h.GET(new Request(URL_))).text();
    expect(JSON.parse(anonymous)).toEqual({ executionAvailable: true, signedIn: false, limits });
    const token = cookieOf(await h.POST(signIn(CODE))).split(";")[0] ?? "";
    expect(await (await h.GET(new Request(URL_, { headers: { cookie: token } }))).json()).toEqual({ executionAvailable: true, signedIn: true, limits });
    // No secrets, hashes, code ids, throttling or deadlines: only what a request may ask for.
    const secrets = [ENV.LLM_SESSION_KEYS ?? "", ENV.LLM_ACCESS_CODES ?? "", CODE, "alice"].flatMap((v) => v.split(/[:,]/)).filter((v) => v.length > 3);
    for (const value of secrets) expect(anonymous).not.toContain(value);
    expect(anonymous).not.toMatch(/requestsPerMinute|burst|Concurrent|Timeout|enabled/);
  });

  it("publishes nothing while misconfigured or without a provider", async () => {
    for (const h of [handlers({ LLM_ALLOWED_EFFORT: "turbo" }), handlers({}, false)]) expect(await (await h.GET(new Request(URL_))).json()).toEqual({ executionAvailable: false, signedIn: false, limits: null });
  });
});
