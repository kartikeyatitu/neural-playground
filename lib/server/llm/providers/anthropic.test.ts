import Anthropic from "@anthropic-ai/sdk";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { LlmRequest } from "../../../llm/contract";
import { findModel, type ModelCapabilities } from "../../../llm/models";
import { effectiveEffort } from "../../../llm/policy";
import { ProviderError, type ProviderCall } from "../provider";
import { ANTHROPIC_API_URL, classifyAnthropicError, createAnthropicMessagesApi, createAnthropicProvider, guardRequests, UnsafeRequestError, type MessagesApi } from "./anthropic";

const HAIKU = findModel("claude-haiku-5-5");
if (!HAIKU) throw new Error("missing model");
const KEY = "sk-ant-test-0000000000000000000000000000";
const request: LlmRequest = { model: "claude-haiku-5-5", system: "You are a PostgreSQL expert.", messages: [{ role: "user", content: "Retrieve employees in Engineering." }], settings: { maxOutputTokens: 512 }, stream: false };
const call = (over: Partial<ProviderCall> = {}, req: LlmRequest = request, model: ModelCapabilities = HAIKU): ProviderCall => ({ request: req, model, effort: effectiveEffort(req, model), signal: new AbortController().signal, timeoutMs: 21_500, ...over });

const MESSAGE = {
  id: "msg_01",
  type: "message",
  role: "assistant",
  model: "claude-haiku-5-5",
  content: [{ type: "text", text: "SELECT id, name FROM employees WHERE department = 'Engineering';", citations: null }],
  stop_reason: "end_turn",
  stop_sequence: null,
  usage: { input_tokens: 31, output_tokens: 18, cache_creation_input_tokens: null, cache_read_input_tokens: null },
};

/** A network-free MessagesApi that records what the adapter sent. */
function fakeApi(answer: (n: number) => unknown | Promise<unknown>) {
  const sent: { params: Anthropic.MessageCreateParamsNonStreaming; options: { signal: AbortSignal; timeout: number; maxRetries: number } }[] = [];
  const api: MessagesApi = {
    async create(params, options) {
      sent.push({ params, options });
      const result = await answer(sent.length);
      if (result instanceof Error) throw result;
      return result;
    },
    stream: () => Promise.reject(new Error("not a streaming test")),
  };
  return { api, sent };
}

const apiError = (status: number, type: string, headers: Record<string, string> = {}, details?: Record<string, string>) =>
  Anthropic.APIError.generate(status, { type: "error", error: { type, message: `upstream detail for ${KEY}`, ...(details ? { details } : {}) }, request_id: "req_err_1" }, undefined, new Headers({ "request-id": "req_err_1", ...headers }));

async function failure(promise: Promise<unknown>): Promise<ProviderError> {
  const error: unknown = await promise.then(
    () => null,
    (e: unknown) => e,
  );
  if (!(error instanceof ProviderError)) throw new Error(`expected a ProviderError, got ${String(error)}`);
  return error;
}

afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

// #region tests-anthropic-adapter
describe("Anthropic adapter with an injected SDK double", () => {
  it("makes one call with the request's signal, its remaining deadline and no SDK retries", async () => {
    const { api, sent } = fakeApi(() => MESSAGE);
    const c = call();
    const output = await createAnthropicProvider(api).generate(c);
    expect(output).toMatchObject({ model: "claude-haiku-5-5", text: MESSAGE.content[0]?.text, stopReason: "end", usage: { inputTokens: 31, outputTokens: 18 } });
    expect(sent).toHaveLength(1);
    expect(sent[0]?.options).toEqual({ signal: c.signal, timeout: 21_500, maxRetries: 0 });
    expect(sent[0]?.params).toMatchObject({ model: "claude-haiku-5-5", max_tokens: 512, system: "You are a PostgreSQL expert.", output_config: { effort: "medium" }, stream: false });
  });

  it("refuses, without sending anything, a call that bypassed validation", async () => {
    const { api, sent } = fakeApi(() => MESSAGE);
    const provider = createAnthropicProvider(api);
    const bad: ProviderCall[] = [
      call({}, { ...request, settings: { maxOutputTokens: 512, temperature: 0.2 } }),
      call({}, { ...request, stream: true }),
      call({}, { ...request, model: "claude-opus-5-6" }),
      call({}, { ...request, settings: { maxOutputTokens: 500_000 } }),
      call({ effort: "max" }, request, { ...HAIKU, effort: { levels: ["low"], defaultLevel: "low" } }),
    ];
    for (const c of bad) expect((await failure(provider.generate(c))).kind).toBe("rejected");
    expect(sent).toHaveLength(0);
  });

  it("treats an unexpected answer as an invalid response, keeping the provider request id", async () => {
    const odd = { ...MESSAGE, model: "claude-opus-5-6" };
    Object.defineProperty(odd, "_request_id", { value: "req_odd", enumerable: false });
    const e = await failure(createAnthropicProvider(fakeApi(() => odd).api).generate(call()));
    expect(e).toMatchObject({ kind: "invalid-response", providerRequestId: "req_odd" });
    const tool = { ...MESSAGE, content: [{ type: "tool_use", id: "t1", name: "run_sql", input: { sql: "DROP TABLE x" } }] };
    expect((await failure(createAnthropicProvider(fakeApi(() => tool).api).generate(call()))).kind).toBe("invalid-response");
  });

  it("classifies SDK errors by type and status, never by message, and keeps no upstream wording", async () => {
    const cases: [unknown, string][] = [
      [apiError(400, "invalid_request_error"), "rejected"],
      [apiError(401, "authentication_error"), "auth"],
      [apiError(402, "billing_error"), "account"],
      [apiError(403, "permission_error"), "auth"],
      [apiError(404, "not_found_error"), "rejected"],
      [apiError(413, "request_too_large"), "rejected"],
      [apiError(429, "rate_limit_error", { "retry-after": "7" }), "rate-limited"],
      [apiError(429, "rate_limit_error", {}, { error_code: "enforced_spend_limit_reached" }), "account"],
      [apiError(400, "invalid_request_error", {}, { error_code: "workspace_spend_limit_reached" }), "account"],
      [apiError(500, "api_error"), "unavailable"],
      [apiError(504, "timeout_error"), "timeout"],
      [apiError(529, "overloaded_error"), "overloaded"],
      [new Anthropic.APIConnectionError({ message: "socket hang up" }), "unavailable"],
      [new Anthropic.APIConnectionTimeoutError(), "timeout"],
      [new Anthropic.APIUserAbortError(), "cancelled"],
    ];
    for (const [error, kind] of cases) {
      const e = await failure(createAnthropicProvider(fakeApi(() => error).api).generate(call()));
      expect(e.kind, kind).toBe(kind);
      expect(e.message).not.toContain(KEY);
      expect(e.message).not.toContain("upstream detail");
    }
    const limited = classifyAnthropicError(apiError(429, "rate_limit_error", { "retry-after": "7" }));
    expect(limited).toMatchObject({ kind: "rate-limited", retryAfterMs: 7_000, providerRequestId: "req_err_1" });
    expect(classifyAnthropicError(apiError(429, "rate_limit_error", { "retry-after": "86400" }))).toMatchObject({ retryAfterMs: 60_000 });
    expect(classifyAnthropicError(apiError(429, "rate_limit_error", { "retry-after": "soon" }))).toMatchObject({ retryAfterMs: undefined });
    const unknown = new TypeError("not from the SDK");
    expect(classifyAnthropicError(unknown)).toBe(unknown);
  });
});

describe("Anthropic adapter with the real SDK and a fake fetch (no network)", () => {
  type Seen = { url: string; headers: Headers; body: Record<string, unknown> };
  function fakeFetch(respond: (seen: Seen, signal: AbortSignal | null | undefined) => Promise<Response> | Response) {
    const seen: Seen[] = [];
    const fetch = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      const s: Seen = { url: String(input instanceof Request ? input.url : input), headers: new Headers(init?.headers), body: JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown> };
      seen.push(s);
      return respond(s, init?.signal);
    });
    return { fetch, seen };
  }
  const json = (body: unknown, status = 200, headers: Record<string, string> = {}) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", "request-id": "req_live_shape", ...headers } });

  it("serializes the request exactly once to the fixed API URL, ignoring environment overrides", async () => {
    vi.stubEnv("ANTHROPIC_BASE_URL", "https://attacker.example");
    vi.stubEnv("ANTHROPIC_AUTH_TOKEN", "env-token-should-not-be-used");
    vi.stubEnv("ANTHROPIC_LOG", "debug");
    const logs = [vi.spyOn(console, "debug"), vi.spyOn(console, "info"), vi.spyOn(console, "warn"), vi.spyOn(console, "log")];
    const { fetch, seen } = fakeFetch(() => json(MESSAGE));
    const output = await createAnthropicProvider(createAnthropicMessagesApi(KEY, { fetch })).generate(call());
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(seen[0]?.url).toBe(`${ANTHROPIC_API_URL}/v1/messages`);
    const headers = Object.fromEntries(seen[0]?.headers.entries() ?? []);
    expect(headers.authorization).toBe(`Bearer ${KEY}`);
    expect(JSON.stringify(headers)).not.toContain("env-token-should-not-be-used");
    expect(headers["anthropic-version"]).toMatch(/^\d{4}-\d{2}-\d{2}$/);
    expect(seen[0]?.body).toEqual({ model: "claude-haiku-5-5", max_tokens: 512, system: "You are a PostgreSQL expert.", messages: [{ role: "user", content: "Retrieve employees in Engineering." }], output_config: { effort: "medium" }, stream: false });
    expect(output).toMatchObject({ providerRequestId: "req_live_shape", usage: { inputTokens: 31, outputTokens: 18 } });
    for (const spy of logs) expect(spy).not.toHaveBeenCalled();
  });

  it("never lets ANTHROPIC_CUSTOM_HEADERS replace our key or add beta headers: nothing is sent (PR #19 review)", async () => {
    for (const headers of ["x-api-key: sk-ant-other-workspace", "authorization: Bearer someone-else", "anthropic-beta: some-beta"]) {
      vi.stubEnv("ANTHROPIC_CUSTOM_HEADERS", headers);
      const { fetch } = fakeFetch(() => json(MESSAGE));
      const e = await failure(createAnthropicProvider(createAnthropicMessagesApi(KEY, { fetch })).generate(call()));
      expect(e.kind, headers).toBe("auth");
      expect(fetch, headers).not.toHaveBeenCalled();
    }
  });

  it("guards the outgoing request: exact endpoint, exactly our Bearer key, no other credential or beta header", async () => {
    const inner = vi.fn(async () => new Response("{}"));
    const guarded = guardRequests(KEY, inner);
    const ok = { headers: { authorization: `Bearer ${KEY}`, "content-type": "application/json" } };
    await guarded(`${ANTHROPIC_API_URL}/v1/messages`, ok);
    expect(inner).toHaveBeenCalledTimes(1);
    const refused: [string, RequestInit][] = [
      ["https://attacker.example/v1/messages", ok],
      [`${ANTHROPIC_API_URL}/v1/models`, ok],
      [`${ANTHROPIC_API_URL}/v1/messages`, { headers: { authorization: "Bearer other" } }],
      [`${ANTHROPIC_API_URL}/v1/messages`, { headers: { authorization: `Bearer ${KEY}`, "x-api-key": "other" } }],
      [`${ANTHROPIC_API_URL}/v1/messages`, { headers: { authorization: `Bearer ${KEY}`, "anthropic-beta": "x" } }],
      [`${ANTHROPIC_API_URL}/v1/messages`, {}],
    ];
    for (const [url, init] of refused) await expect(guarded(url, init)).rejects.toBeInstanceOf(UnsafeRequestError);
    expect(inner).toHaveBeenCalledTimes(1);
  });

  it("does not retry overload or rate limits: one attempt, then a classified error", async () => {
    for (const [status, type, kind] of [
      [529, "overloaded_error", "overloaded"],
      [429, "rate_limit_error", "rate-limited"],
      [500, "api_error", "unavailable"],
    ] as const) {
      const { fetch } = fakeFetch(() => json({ type: "error", error: { type, message: "busy" } }, status, { "retry-after": "2" }));
      const e = await failure(createAnthropicProvider(createAnthropicMessagesApi(KEY, { fetch })).generate(call()));
      expect(e.kind).toBe(kind);
      expect(fetch).toHaveBeenCalledTimes(1);
    }
  });

  it("passes cancellation to the HTTP request, and enforces the remaining deadline as the SDK timeout", async () => {
    const hanging = () =>
      fakeFetch(
        (_s, signal) =>
          new Promise<Response>((_, reject) => {
            signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")), { once: true });
          }),
      );
    const controller = new AbortController();
    const cancelled = hanging();
    const pending = createAnthropicProvider(createAnthropicMessagesApi(KEY, { fetch: cancelled.fetch })).generate(call({ signal: controller.signal }));
    await vi.waitFor(() => expect(cancelled.fetch).toHaveBeenCalledTimes(1));
    controller.abort();
    expect((await failure(pending)).kind).toBe("cancelled");

    const slow = hanging();
    const timedOut = await failure(createAnthropicProvider(createAnthropicMessagesApi(KEY, { fetch: slow.fetch })).generate(call({ timeoutMs: 30 })));
    expect(timedOut.kind).toBe("timeout");
    expect(slow.fetch).toHaveBeenCalledTimes(1);
  });
});
// #endregion

/**
 * Redirects (M4B review). These use Node's real `fetch` against two loopback servers on 127.0.0.1
 * (nothing leaves the machine): "api" stands in for api.anthropic.com and answers with a redirect,
 * "elsewhere" is a different origin. Every request either server receives is recorded, so the tests
 * show what a redirect would really have caused, not what a fake fetch claims.
 */
describe("Anthropic request guard and redirects (real fetch, loopback only)", () => {
  type Hit = { readonly path: string; readonly authorization: string | null };
  async function loopback(answer: (path: string) => { status: number; headers?: Record<string, string>; body?: string }) {
    const { createServer } = await import("node:http");
    const hits: Hit[] = [];
    const server = createServer((req, res) => {
      req.resume();
      req.on("end", () => {
        hits.push({ path: req.url ?? "", authorization: req.headers.authorization ?? null });
        const a = answer(req.url ?? "");
        res.writeHead(a.status, { "content-type": "application/json", ...a.headers });
        res.end(a.body ?? "{}");
      });
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const address = server.address();
    if (address === null || typeof address === "string") throw new Error("no port");
    return { origin: `http://127.0.0.1:${address.port}`, hits, close: () => new Promise<void>((resolve) => server.close(() => resolve())) };
  }
  /** Real fetch, with the fixed API origin pointed at the loopback "api" server (after the guard ran). */
  const towards = (origin: string): Parameters<typeof guardRequests>[1] => (input, init) => fetch(String(input).replace(ANTHROPIC_API_URL, origin), init);

  it("always sends with redirect: \"error\", whatever the caller asked for", async () => {
    const inner = vi.fn(async (_input: string | URL | Request, init?: RequestInit) => new Response(init?.redirect ?? "unset"));
    const guarded = guardRequests(KEY, inner);
    for (const redirect of [undefined, "follow", "manual"] as const) {
      const init: RequestInit = { headers: { authorization: `Bearer ${KEY}` }, ...(redirect ? { redirect } : {}) };
      expect(await (await guarded(`${ANTHROPIC_API_URL}/v1/messages`, init)).text()).toBe("error");
    }
  });

  it("makes exactly one outbound request when the API answers with a redirect, to another origin or its own", async () => {
    for (const status of [301, 302, 303, 307, 308]) {
      const target = await loopback(() => ({ status: 200, body: JSON.stringify(MESSAGE) }));
      const api = await loopback((path) => (path === "/v1/messages" ? { status, headers: { location: `${target.origin}/v1/messages` } } : { status: 200 }));
      try {
        const e = await failure(createAnthropicProvider(createAnthropicMessagesApi(KEY, { fetch: towards(api.origin) })).generate(call()));
        expect(e.kind, `HTTP ${status}`).toBe("unavailable");
        expect(api.hits, `HTTP ${status}`).toHaveLength(1);
        expect(target.hits, `HTTP ${status}: the redirect target was contacted`).toHaveLength(0);
      } finally {
        await Promise.all([target.close(), api.close()]);
      }
    }
    // Same origin: a redirect to another path on the API host is refused too, so the key is never
    // sent to a path the guard did not check.
    const sameOrigin = await loopback((path) => (path === "/v1/messages" ? { status: 307, headers: { location: "/v1/other" } } : { status: 200, body: JSON.stringify(MESSAGE) }));
    try {
      const e = await failure(createAnthropicProvider(createAnthropicMessagesApi(KEY, { fetch: towards(sameOrigin.origin) })).generate(call()));
      expect(e.kind).toBe("unavailable");
      expect(sameOrigin.hits.map((h) => h.path)).toEqual(["/v1/messages"]);
    } finally {
      await sameOrigin.close();
    }
  });

  it("control: without the guard's setting, fetch follows the same redirect and re-sends the request", async () => {
    // Shows the scenario above is real: plain fetch (redirect "follow", its default) makes a second
    // request, and on the same origin it carries the Bearer key to the unchecked path.
    const server = await loopback((path) => (path === "/v1/messages" ? { status: 307, headers: { location: "/v1/other" } } : { status: 200, body: "{}" }));
    try {
      await fetch(`${server.origin}/v1/messages`, { method: "POST", headers: { authorization: `Bearer ${KEY}` }, body: "{}" });
      expect(server.hits).toEqual([
        { path: "/v1/messages", authorization: `Bearer ${KEY}` },
        { path: "/v1/other", authorization: `Bearer ${KEY}` },
      ]);
    } finally {
      await server.close();
    }
  });
});
