import Anthropic from "@anthropic-ai/sdk";
import { createHash, randomBytes } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createSessionToken } from "../auth/session";
import { parseServerConfig, type ConfigResult, type Env } from "../config/env";
import { createLimiterStore, type LimiterStore } from "../limiter-store";
import { createGenerateHandler, type ExecutionDeps, type ExecutionLog } from "./execution";
import type { LlmProvider } from "./provider";
import { createAnthropicProvider, type MessagesApi } from "./providers/anthropic";
import { createTestProvider, TEST_OUTPUT_PREFIX, type TestScenario } from "./test-provider";

const ORIGIN = "https://playground.example";
const URL_ = `${ORIGIN}/api/llm/generate`;
const PROMPT = "SECRET-PROMPT-TEXT: list engineers";
const sha = (s: string) => createHash("sha256").update(s).digest("hex");
const KEY = randomBytes(32).toString("base64url");
const ENV: Env = { LLM_ENABLED: "true", LLM_SESSION_KEYS: `k1:${KEY}`, LLM_ACCESS_CODES: `alice:${sha("alice-access-code-123456")},bob:${sha("bob-access-code-1234567")}` };
const T0 = Date.UTC(2026, 11, 24);

let setups = 0;
function setup(options: { env?: Env; scenario?: TestScenario; provider?: LlmProvider | null; store?: LimiterStore; config?: () => ConfigResult } = {}) {
  // Unique request ids across setups that share a store (production uses random UUIDs).
  const prefix = `s${(setups += 1)}`;
  const provider = options.provider === undefined ? createTestProvider(options.scenario ?? { kind: "success" }) : options.provider;
  const logs: ExecutionLog[] = [];
  const store = options.store ?? createLimiterStore();
  let n = 0;
  const deps: ExecutionDeps = {
    config: options.config ?? (() => parseServerConfig({ ...ENV, ...options.env })),
    provider: () => provider,
    store,
    now: () => Date.now(),
    monotonic: () => Date.now(),
    requestId: () => `${prefix}-req-${(n += 1)}`,
    log: (e) => logs.push(e),
  };
  // Cookies are signed with the test configuration, independently of the deps under test.
  const signing = parseServerConfig({ ...ENV, ...options.env });
  const cookie = (codeId = "alice", at = Date.now()) => (signing.enabled ? `np_llm_session=${createSessionToken(codeId, Math.floor(at / 1_000), signing.config)}` : signing.reason === "disabled" ? `np_llm_session=${createSessionToken(codeId, Math.floor(at / 1_000), enabledConfig())}` : "");
  return { handle: createGenerateHandler(deps), provider, logs, store, cookie };
}

function enabledConfig() {
  const r = parseServerConfig(ENV);
  if (!r.enabled) throw new Error("test config invalid");
  return r.config;
}
const body = (over: Record<string, unknown> = {}) => JSON.stringify({ model: "claude-haiku-5-5", messages: [{ role: "user", content: PROMPT }], settings: { maxOutputTokens: 256 }, stream: false, ...over });
function post(cookie: string, payload: BodyInit | null = body(), headers: Record<string, string> = {}, signal?: AbortSignal) {
  return new Request(URL_, { method: "POST", body: payload, headers: { origin: ORIGIN, "sec-fetch-site": "same-origin", "content-type": "application/json", cookie, ...headers }, ...(signal ? { signal } : {}), duplex: "half" } as RequestInit);
}
const calls = (p: LlmProvider | null) => (p && "calls" in p && Array.isArray(p.calls) ? p.calls.length : 0);
const errorOf = async (r: Response) => ((await r.json()) as { error: { code: string; fields?: { path: string }[] } }).error;
/** A body that arrives in one piece after `delayMs`, and records whether the server cancelled it. */
function slowBody(delayMs: number, payload = body()) {
  const state = { cancelled: false };
  let sent = false;
  const stream = new ReadableStream<Uint8Array>({
    async pull(c) {
      if (sent) {
        c.close();
        return;
      }
      await new Promise((r) => setTimeout(r, delayMs));
      sent = true;
      c.enqueue(new TextEncoder().encode(payload));
    },
    cancel() {
      state.cancelled = true;
    },
  });
  return Object.assign(stream, { state });
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(T0);
});
afterEach(() => vi.useRealTimers());

// #region tests-execution
describe("POST /api/llm/generate: success", () => {
  it("runs the injected test provider and returns a normalized, uncacheable response", async () => {
    const t = setup();
    const r = await t.handle(post(t.cookie()));
    expect(r.status).toBe(200);
    expect(r.headers.get("cache-control")).toBe("no-store");
    expect(r.headers.get("x-request-id")).toMatch(/^s\d+-req-1$/);
    const json = (await r.json()) as { response: { text: string; model: string } };
    expect(json.response.text.startsWith(TEST_OUTPUT_PREFIX)).toBe(true);
    expect(json.response.model).toBe("test-provider");
    expect(t.store.size().leases).toBe(0);
  });

  it("logs metadata only: never the prompt, the code or the session token", async () => {
    const t = setup();
    const cookie = t.cookie();
    await t.handle(post(cookie));
    const text = JSON.stringify(t.logs);
    expect(t.logs).toHaveLength(1);
    expect(t.logs[0]).toMatchObject({ route: "generate", status: 200, outcome: "ok", codeId: "alice", model: "claude-haiku-5-5", durationMs: 0, provider: "test-provider" });
    // The test provider reports no usage or request id, so none is logged (never a made-up zero).
    expect(Object.keys(t.logs[0] ?? {}).sort()).toEqual(["codeId", "durationMs", "model", "outcome", "provider", "requestId", "route", "status"]);
    expect(text).not.toContain(PROMPT);
    expect(text).not.toContain(cookie.split("=")[1] ?? "x");
    expect(text).not.toContain("alice-access-code");
  });
});

describe("POST /api/llm/generate: execution guards never reach the provider", () => {
  it("is unavailable when disabled, misconfigured, or without a provider (production in M3)", async () => {
    for (const t of [setup({ env: { LLM_ENABLED: "false" } }), setup({ env: { LLM_SESSION_KEYS: "" } }), setup({ provider: null })]) {
      const r = await t.handle(post(t.cookie()));
      expect(r.status).toBe(503);
      expect(await errorOf(r)).toMatchObject({ code: "disabled" });
      expect(calls(t.provider)).toBe(0);
    }
  });

  it("rejects other methods, cross-site requests and non-JSON bodies", async () => {
    const t = setup();
    expect((await t.handle(new Request(URL_, { method: "GET" }))).status).toBe(405);
    expect((await t.handle(post(t.cookie(), body(), { origin: "https://evil.example" }))).status).toBe(403);
    expect((await t.handle(post(t.cookie(), body(), { "sec-fetch-site": "cross-site" }))).status).toBe(403);
    const noOrigin = new Request(URL_, { method: "POST", body: body(), headers: { "content-type": "application/json", cookie: t.cookie() } });
    expect((await t.handle(noOrigin)).status).toBe(403);
    expect((await t.handle(post(t.cookie(), body(), { "content-type": "text/plain" }))).status).toBe(415);
    expect((await t.handle(post(t.cookie(), body(), { "content-type": "application/x-www-form-urlencoded" }))).status).toBe(415);
    expect(calls(t.provider)).toBe(0);
  });

  it("requires a valid, unexpired, unrevoked session on every request", async () => {
    const t = setup();
    const cookie = t.cookie();
    expect((await t.handle(post(""))).status).toBe(401);
    expect((await t.handle(post(cookie.replace("alice", "bob")))).status).toBe(401);
    expect((await t.handle(post(t.cookie("alice", T0 - 7_200_000)))).status).toBe(401);
    const revoked = setup({ env: { LLM_REVOKED_CODE_IDS: "alice" } });
    expect((await revoked.handle(post(cookie))).status).toBe(401);
    const rotated = setup({ env: { LLM_SESSION_KEYS: `k2:${randomBytes(32).toString("base64url")}` } });
    expect((await rotated.handle(post(cookie))).status).toBe(401);
    expect(calls(t.provider) + calls(revoked.provider) + calls(rotated.provider)).toBe(0);
  });

  it("bounds the body: declared, undeclared and misleading lengths", async () => {
    const t = setup({ env: { LLM_MAX_BODY_BYTES: "2048" } });
    const big = body({ system: "x".repeat(4_000) });
    expect((await t.handle(post(t.cookie(), big))).status).toBe(413);
    const chunks = new ReadableStream<Uint8Array>({
      start(c) {
        for (let i = 0; i < 10; i += 1) c.enqueue(new TextEncoder().encode("x".repeat(500)));
        c.close();
      },
    });
    expect((await t.handle(post(t.cookie(), chunks))).status).toBe(413);
    expect((await t.handle(post(t.cookie(), big, { "content-length": "10" }))).status).toBe(413);
    expect(calls(t.provider)).toBe(0);
  });

  it("rejects malformed JSON, unknown fields, unsupported settings, unknown models and bad conversations", async () => {
    const t = setup({ env: { LLM_REQUESTS_PER_MINUTE: "100", LLM_BURST: "100" } });
    const cases: [BodyInit, string][] = [
      ["{not json", ""],
      [body({ apiKey: "sk-x" }), "apiKey"],
      [body({ settings: { maxOutputTokens: 256, temperature: 0.2 } }), "settings.temperature"],
      [body({ model: "claude-opus-5-6" }), "model"],
      [body({ model: "claude-sonnet-5-6", settings: { maxOutputTokens: 256, effort: "max" } }), "settings.effort"],
      [body({ settings: { maxOutputTokens: 4_096 } }), "settings.maxOutputTokens"],
      [body({ messages: [{ role: "assistant", content: "x" }] }), "messages[0].role"],
      [body({ messages: [] }), "messages"],
      ['{"__proto__":{"admin":true},"model":"claude-haiku-5-5"}', "__proto__"],
      [body({ stream: true }), "stream"],
    ];
    for (const [payload, path] of cases) {
      const r = await t.handle(post(t.cookie(), payload));
      expect(r.status, path).toBe(400);
      if (path !== "") expect((await errorOf(r)).fields?.map((f) => f.path), path).toContain(path);
    }
    expect(calls(t.provider)).toBe(0);
  });
});

describe("POST /api/llm/generate: rate limits and concurrency", () => {
  it("allows the configured burst per access code, then 429 with Retry-After; other codes are independent", async () => {
    const t = setup();
    for (let i = 0; i < 3; i += 1) expect((await t.handle(post(t.cookie()))).status).toBe(200);
    const limited = await t.handle(post(t.cookie()));
    expect(limited.status).toBe(429);
    expect(limited.headers.get("retry-after")).toBe("6");
    expect((await t.handle(post(t.cookie("bob")))).status).toBe(200);
    vi.setSystemTime(T0 + 6_000);
    expect((await t.handle(post(t.cookie()))).status).toBe(200);
  });

  it("applies an instance-wide limit across access codes", async () => {
    const t = setup({ env: { LLM_INSTANCE_REQUESTS_PER_MINUTE: "2" } });
    expect((await t.handle(post(t.cookie("alice")))).status).toBe(200);
    expect((await t.handle(post(t.cookie("bob")))).status).toBe(200);
    expect((await t.handle(post(t.cookie("bob")))).status).toBe(429);
  });

  it("allows one request at a time per access code (429) and bounds the instance (503)", async () => {
    const t = setup({ scenario: { kind: "success", delayMs: 1_000 }, env: { LLM_MAX_CONCURRENT_PER_INSTANCE: "2", LLM_MAX_CONCURRENT_PER_SESSION: "1" } });
    const first = t.handle(post(t.cookie("alice")));
    await vi.advanceTimersByTimeAsync(10);
    const second = await t.handle(post(t.cookie("alice")));
    expect(second.status).toBe(429);
    expect(await errorOf(second)).toMatchObject({ code: "busy" });
    const bob = t.handle(post(t.cookie("bob")));
    await vi.advanceTimersByTimeAsync(10);
    // A third access code would exceed the instance limit of 2.
    const carol = setup({ env: { LLM_ACCESS_CODES: `${ENV.LLM_ACCESS_CODES},carol:${sha("carol-access-code-12345")}`, LLM_MAX_CONCURRENT_PER_INSTANCE: "2" }, store: t.store });
    const busy = await carol.handle(post(carol.cookie("carol")));
    expect(busy.status).toBe(503);
    await vi.advanceTimersByTimeAsync(1_000);
    expect((await first).status).toBe(200);
    expect((await bob).status).toBe(200);
    expect(t.store.size().leases).toBe(0);
  });

  it("releases the lease on every outcome: success, provider failure, invalid output, timeout and cancellation", async () => {
    for (const scenario of [{ kind: "success" }, { kind: "provider-error", error: "unavailable" }, { kind: "unexpected-error" }, { kind: "invalid-response" }, { kind: "hang" }] as const) {
      const t = setup({ scenario, env: { LLM_REQUEST_TIMEOUT_MS: "1000" } });
      const pending = t.handle(post(t.cookie()));
      await vi.advanceTimersByTimeAsync(1_000);
      const r = await pending;
      await vi.advanceTimersByTimeAsync(0);
      expect(t.store.size().leases, scenario.kind).toBe(0);
      expect([200, 502, 504], scenario.kind).toContain(r.status);
    }
    const t = setup({ scenario: { kind: "success", delayMs: 5_000 } });
    const controller = new AbortController();
    const pending = t.handle(post(t.cookie(), body(), {}, controller.signal));
    await vi.advanceTimersByTimeAsync(100);
    controller.abort();
    expect((await pending).status).toBe(499);
    await vi.advanceTimersByTimeAsync(0);
    expect(t.store.size().leases).toBe(0);
  });

  it("starts the lease when the work starts, so a slow upload cannot backdate it (PR #17 review)", async () => {
    const t = setup({ scenario: { kind: "success", delayMs: 10_000 } });
    const first = t.handle(post(t.cookie(), slowBody(8_000)));
    await vi.advanceTimersByTimeAsync(9_000); // body done at 8 s; provider runs until 18 s
    const second = await t.handle(post(t.cookie()));
    expect(second.status).toBe(429); // the first request's lease is live
    await vi.advanceTimersByTimeAsync(10_000);
    expect((await first).status).toBe(200);
    expect(t.store.size().leases).toBe(0);
  });
  it("maps timeouts to 504 and keeps capacity held while a provider that ignores cancellation is still running", async () => {
    const t = setup({ scenario: { kind: "ignores-cancellation", delayMs: 3_000 }, env: { LLM_REQUEST_TIMEOUT_MS: "1000" } });
    const pending = t.handle(post(t.cookie()));
    await vi.advanceTimersByTimeAsync(1_000);
    expect((await pending).status).toBe(504);
    expect(t.store.size().leases).toBe(1); // the provider is still working
    const blocked = await t.handle(post(t.cookie()));
    expect(blocked.status).toBe(429);
    await vi.advanceTimersByTimeAsync(2_000);
    expect(t.store.size().leases).toBe(0); // released when the late work ended; its answer was discarded
  });

  it("maps provider failures to 502 with safe messages", async () => {
    for (const [scenario, code] of [
      [{ kind: "provider-error", error: "rejected" }, "provider-rejected"],
      [{ kind: "unexpected-error" }, "provider-unavailable"],
      [{ kind: "invalid-response" }, "invalid-provider-response"],
    ] as const) {
      const r = await setup({ scenario }).handle(post(setup().cookie()));
      expect(r.status).toBe(502);
      const error = await errorOf(r);
      expect(error.code).toBe(code);
      expect(JSON.stringify(error)).not.toMatch(/internal details|TypeError|stack/i);
    }
  });

  it("answers 500 with a safe message if a dependency throws unexpectedly", async () => {
    const t = setup({
      config: () => {
        throw new Error("boom: secret path /var/secret");
      },
    });
    const r = await t.handle(post(""));
    expect(r.status).toBe(500);
    expect(JSON.stringify(await r.json())).not.toContain("secret");
  });
});
describe("POST /api/llm/generate: one request deadline (M3 review 6.1 and 6.2)", () => {
  it("never reaches the provider for a request cancelled before it starts", async () => {
    const t = setup();
    const controller = new AbortController();
    controller.abort();
    const r = await t.handle(post(t.cookie(), body(), {}, controller.signal));
    expect(r.status).toBe(499);
    expect(calls(t.provider)).toBe(0);
    expect(t.store.size().leases).toBe(0);
  });

  it("abandons a stalled upload at the upload deadline: 408, the stream cancelled, no lease, no provider call", async () => {
    const t = setup();
    let cancelled = false;
    const stalled = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(new TextEncoder().encode('{"model":"claude-haiku-5-5",'));
      },
      cancel() {
        cancelled = true;
      },
    });
    const pending = t.handle(post(t.cookie(), stalled));
    await vi.advanceTimersByTimeAsync(10_000);
    const r = await pending;
    expect(r.status).toBe(408);
    expect(await errorOf(r)).toMatchObject({ code: "timeout" });
    expect(cancelled).toBe(true);
    expect(calls(t.provider)).toBe(0);
    expect(t.store.size().leases).toBe(0);
    expect(t.logs.at(-1)?.outcome).toBe("body-timeout");
  });

  it("stops reading an upload the client aborts, without reaching the provider", async () => {
    const t = setup();
    const controller = new AbortController();
    const upload = slowBody(5_000);
    const pending = t.handle(post(t.cookie(), upload, {}, controller.signal));
    await vi.advanceTimersByTimeAsync(1_000);
    controller.abort();
    expect((await pending).status).toBe(499);
    expect(upload.state.cancelled).toBe(true);
    expect(calls(t.provider)).toBe(0);
    expect(t.store.size().leases).toBe(0);
  });

  it("gives the provider only the time the upload left, so a slow upload cannot start a full-length call", async () => {
    const t = setup({ scenario: { kind: "hang" } });
    const pending = t.handle(post(t.cookie(), slowBody(8_000)));
    const settle = vi.fn();
    void pending.then(settle);
    await vi.advanceTimersByTimeAsync(8_000);
    const call = t.provider && "calls" in t.provider && Array.isArray(t.provider.calls) ? t.provider.calls[0] : undefined;
    expect(call).toMatchObject({ timeoutMs: 22_000 }); // 30 s deadline minus 8 s of upload
    await vi.advanceTimersByTimeAsync(21_999);
    expect(settle).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    expect((await pending).status).toBe(504); // at 30 s overall, not 30 s after the upload
    await vi.advanceTimersByTimeAsync(0);
    expect(t.store.size().leases).toBe(0);
  });

  it("refuses to call the provider when the deadline has nearly run out before it", async () => {
    const t = setup({ env: { LLM_REQUEST_TIMEOUT_MS: "10000", LLM_UPLOAD_TIMEOUT_MS: "10000" } });
    const pending = t.handle(post(t.cookie(), slowBody(9_500)));
    await vi.advanceTimersByTimeAsync(9_500);
    const r = await pending;
    expect(r.status).toBe(504);
    expect(await errorOf(r)).toMatchObject({ code: "timeout" });
    expect(t.logs.at(-1)?.outcome).toBe("deadline-before-provider");
    expect(calls(t.provider)).toBe(0);
    expect(t.store.size().leases).toBe(0);
  });
});
describe("POST /api/llm/generate with the Anthropic adapter and an injected SDK double", () => {
  const ANSWER = "SELECT id, name FROM employees WHERE department = 'Engineering';";
  const message = () => {
    const m = { id: "msg_01", type: "message", role: "assistant", model: "claude-haiku-5-5", content: [{ type: "text", text: ANSWER, citations: null }], stop_reason: "end_turn", stop_sequence: null, usage: { input_tokens: 31, output_tokens: 18, cache_creation_input_tokens: null, cache_read_input_tokens: null } };
    Object.defineProperty(m, "_request_id", { value: "req_011CXYZ", enumerable: false });
    return m;
  };
  /** Stands in for the SDK's messages.create: records each call and answers as told. */
  function sdk(answer: (signal: AbortSignal) => Promise<unknown>) {
    const sent: Anthropic.MessageCreateParamsNonStreaming[] = [];
    const api: MessagesApi = {
      create(params, options) {
        sent.push(params);
        return answer(options.signal);
      },
      stream: () => Promise.reject(new Error("not a streaming test")),
    };
    return { provider: createAnthropicProvider(api), sent };
  }
  /** Like the SDK: settles only when the request's signal aborts. */
  const untilAborted = (signal: AbortSignal) => new Promise<never>((_, reject) => signal.addEventListener("abort", () => reject(new Anthropic.APIUserAbortError()), { once: true }));
  const sdkError = (status: number, type: string, headers: Record<string, string> = {}, details?: Record<string, string>) =>
    Anthropic.APIError.generate(status, { type: "error", error: { type, message: "upstream wording", ...(details ? { details } : {}) } }, undefined, new Headers({ "request-id": "req_err", ...headers }));

  const network = vi.fn(() => Promise.reject(new Error("no network in tests")));
  beforeEach(() => vi.stubGlobal("fetch", network));
  afterEach(() => {
    vi.unstubAllGlobals();
    expect(network).not.toHaveBeenCalled(); // nothing in this block reaches a real network
  });

  it("runs a valid request through the adapter and returns the normalized provider response", async () => {
    const double = sdk(async () => message());
    const t = setup({ provider: double.provider });
    const r = await t.handle(post(t.cookie()));
    expect(r.status).toBe(200);
    const json = (await r.json()) as { response: Record<string, unknown> };
    expect(json.response).toEqual({ model: "claude-haiku-5-5", text: ANSWER, stopReason: "end", usage: { inputTokens: 31, outputTokens: 18, cacheReadInputTokens: null, cacheWriteInputTokens: null }, timing: { totalMs: 0, timeToFirstTextMs: null }, providerRequestId: "req_011CXYZ" });
    expect(double.sent).toEqual([{ model: "claude-haiku-5-5", max_tokens: 256, messages: [{ role: "user", content: PROMPT }], output_config: { effort: "medium" }, stream: false }]);
    expect(t.logs[0]).toMatchObject({ outcome: "ok", provider: "anthropic", providerRequestId: "req_011CXYZ", inputTokens: 31, outputTokens: 18 });
    const logged = JSON.stringify(t.logs);
    expect(logged).not.toContain(PROMPT);
    expect(logged).not.toContain(ANSWER);
  });

  it("never reaches the adapter for disabled, unauthorized, cross-site, invalid or disallowed requests", async () => {
    const double = sdk(async () => message());
    const enabled = setup({ provider: double.provider, env: { LLM_REQUESTS_PER_MINUTE: "100", LLM_BURST: "100" } });
    const disabled = setup({ provider: double.provider, env: { LLM_ENABLED: "false" } });
    const preview = setup({ provider: double.provider, env: { VERCEL_ENV: "preview" } });
    const rejected = [
      await disabled.handle(post(disabled.cookie())),
      await preview.handle(post(preview.cookie())),
      await enabled.handle(post("")),
      await enabled.handle(post(enabled.cookie(), body(), { origin: "https://evil.example" })),
      await enabled.handle(post(enabled.cookie(), body({ model: "claude-opus-5-6" }))),
      await enabled.handle(post(enabled.cookie(), body({ settings: { maxOutputTokens: 256, temperature: 0.2 } }))),
      await enabled.handle(post(enabled.cookie(), body({ settings: { maxOutputTokens: 4_096 } }))),
      await enabled.handle(post(enabled.cookie(), body({ model: "claude-sonnet-5-6", settings: { maxOutputTokens: 256, effort: "max" } }))),
    ];
    expect(rejected.map((r) => r.status)).toEqual([503, 503, 401, 403, 400, 400, 400, 400]);
    expect(double.sent).toHaveLength(0);
  });

  it("makes exactly one provider attempt on overload, throttling or account errors, with safe answers", async () => {
    const cases: [Error, number, string, boolean][] = [
      [sdkError(529, "overloaded_error"), 502, "provider-unavailable", true],
      [sdkError(429, "rate_limit_error", { "retry-after": "7" }), 503, "provider-rate-limited", true],
      [sdkError(429, "rate_limit_error", {}, { error_code: "enforced_spend_limit_reached" }), 502, "provider-unavailable", false],
      [sdkError(401, "authentication_error"), 502, "provider-unavailable", false],
      [sdkError(400, "invalid_request_error"), 502, "provider-rejected", false],
    ];
    for (const [error, status, code, retryable] of cases) {
      const double = sdk(() => Promise.reject(error));
      const t = setup({ provider: double.provider });
      const r = await t.handle(post(t.cookie()));
      expect(r.status, code).toBe(status);
      const e = await errorOf(r);
      expect(e).toMatchObject({ code, retryable });
      expect(JSON.stringify(e)).not.toContain("upstream wording");
      expect(double.sent, code).toHaveLength(1);
      expect(t.logs[0]?.providerRequestId).toBe("req_err");
      if (code === "provider-rate-limited") expect(r.headers.get("retry-after")).toBe("7");
    }
  });

  it("does not start another call after a timeout or a cancellation, and releases capacity", async () => {
    const slow = sdk(untilAborted);
    const timed = setup({ provider: slow.provider, env: { LLM_REQUEST_TIMEOUT_MS: "5000" } });
    const pending = timed.handle(post(timed.cookie()));
    await vi.advanceTimersByTimeAsync(5_000);
    expect((await pending).status).toBe(504);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(slow.sent).toHaveLength(1);
    expect(timed.store.size().leases).toBe(0);

    const cancelledSdk = sdk(untilAborted);
    const t = setup({ provider: cancelledSdk.provider });
    const controller = new AbortController();
    const inflight = t.handle(post(t.cookie(), body(), {}, controller.signal));
    await vi.advanceTimersByTimeAsync(100);
    controller.abort();
    expect((await inflight).status).toBe(499);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(cancelledSdk.sent).toHaveLength(1);
    expect(t.store.size().leases).toBe(0);

    const aborted = new AbortController();
    aborted.abort();
    const never = sdk(async () => message());
    const pre = setup({ provider: never.provider });
    expect((await pre.handle(post(pre.cookie(), body(), {}, aborted.signal))).status).toBe(499);
    expect(never.sent).toHaveLength(0);
  });
});
// #endregion
