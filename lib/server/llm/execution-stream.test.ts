import { createHash, randomBytes } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createSseParser, type SseMessage } from "../../llm/sse";
import { createSessionToken } from "../auth/session";
import { parseServerConfig, type Env } from "../config/env";
import { createLimiterStore, type LimiterStore } from "../limiter-store";
import { createGenerateHandler, type ExecutionDeps, type ExecutionLog } from "./execution";
import type { LlmProvider } from "./provider";
import { createTestProvider, TEST_OUTPUT_PREFIX, type TestStreamStep } from "./test-provider";

const ORIGIN = "https://playground.example";
const sha = (s: string) => createHash("sha256").update(s).digest("hex");
const ENV: Env = { LLM_ENABLED: "true", LLM_STREAMING_ENABLED: "true", LLM_SESSION_KEYS: `k1:${randomBytes(32).toString("base64url")}`, LLM_ACCESS_CODES: `alice:${sha("alice-access-code-123456")}` };

function setup(options: { env?: Env; script?: readonly TestStreamStep[]; provider?: LlmProvider; store?: LimiterStore } = {}) {
  const provider = options.provider ?? createTestProvider({ kind: "success" }, options.script ? { stream: options.script } : {});
  const logs: ExecutionLog[] = [];
  const store = options.store ?? createLimiterStore();
  let n = 0;
  const config = () => parseServerConfig({ ...ENV, ...options.env });
  const deps: ExecutionDeps = { config, provider: () => provider, store, now: () => Date.now(), monotonic: () => Date.now(), requestId: () => `req-${(n += 1)}`, log: (e) => logs.push(e) };
  const signing = parseServerConfig(ENV);
  if (!signing.enabled) throw new Error("test config invalid");
  const cookie = `np_llm_session=${createSessionToken("alice", Math.floor(Date.now() / 1_000), signing.config)}`;
  return { handle: createGenerateHandler(deps), provider, logs, store, cookie };
}
const body = (over: Record<string, unknown> = {}) => JSON.stringify({ model: "claude-haiku-5-5", messages: [{ role: "user", content: "SECRET-PROMPT-TEXT" }], settings: { maxOutputTokens: 256, effort: "low" }, stream: true, ...over });
const post = (cookie: string, payload = body(), signal?: AbortSignal) => new Request(`${ORIGIN}/api/llm/generate`, { method: "POST", body: payload, headers: { origin: ORIGIN, "sec-fetch-site": "same-origin", "content-type": "application/json", cookie }, ...(signal ? { signal } : {}) });

/** Reads a whole SSE response into messages. */
async function events(response: Response): Promise<SseMessage[]> {
  const parser = createSseParser();
  const out: SseMessage[] = [];
  const text = await response.text();
  out.push(...parser.push(text));
  expect(parser.end().incomplete).toBe(false);
  return out;
}
const types = (messages: SseMessage[]) => messages.map((m) => m.event);
const streamCalls = (p: LlmProvider) => ("streamCalls" in p && Array.isArray(p.streamCalls) ? p.streamCalls.length : 0);

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(Date.UTC(2026, 11, 28));
});
afterEach(() => vi.useRealTimers());

// #region tests-execution-stream
describe("POST /api/llm/generate with stream: true", () => {
  it("answers with an uncached event stream: start, the deltas, then one done", async () => {
    const { handle, cookie, logs } = setup();
    const r = await handle(post(cookie));
    expect(r.status).toBe(200);
    expect(r.headers.get("content-type")).toBe("text/event-stream; charset=utf-8");
    expect(r.headers.get("cache-control")).toBe("no-store, no-transform");
    expect(r.headers.get("x-accel-buffering")).toBe("no");
    const messages = await events(r);
    expect(types(messages)).toEqual(["start", "delta", "delta", "done"]);
    expect(JSON.parse(messages[0]?.data ?? "")).toEqual({ type: "start", model: "claude-haiku-5-5", requestId: "req-1" });
    const done = JSON.parse(messages[3]?.data ?? "") as { response: { text: string; usage: { inputTokens: number } } };
    expect(done.response.text).toBe(`${TEST_OUTPUT_PREFIX} streamed.`);
    expect(done.response.usage.inputTokens).toBe(7);
    // One metadata line, at the end of the stream: never the prompt or the text.
    expect(logs).toHaveLength(1);
    expect(logs[0]).toMatchObject({ route: "generate", status: 200, outcome: "ok", stream: true, inputTokens: 7, outputTokens: 3, providerRequestId: "req_test_stream" });
    expect(JSON.stringify(logs)).not.toMatch(/SECRET-PROMPT-TEXT|streamed\./);
  });

  it("is refused before any provider call when streaming is not enabled, while JSON requests still work", async () => {
    const { handle, cookie, provider } = setup({ env: { LLM_STREAMING_ENABLED: "" } });
    const r = await handle(post(cookie));
    expect(r.status).toBe(400);
    expect(await r.json()).toMatchObject({ error: { code: "invalid-request", fields: [{ path: "stream", message: "Streaming is not enabled on this server." }] } });
    expect(streamCalls(provider)).toBe(0);
    const plain = await handle(post(cookie, body({ stream: false })));
    expect(plain.status).toBe(200);
    expect(plain.headers.get("content-type")).toContain("application/json");
  });

  it("keeps every guard: unauthenticated, cross-site and disabled requests never reach the provider", async () => {
    const { handle, provider } = setup();
    expect((await handle(post(""))).status).toBe(401);
    const crossSite = new Request(`${ORIGIN}/api/llm/generate`, { method: "POST", body: body(), headers: { origin: "https://evil.example", "content-type": "application/json" } });
    expect((await handle(crossSite)).status).toBe(403);
    const off = setup({ env: { LLM_ENABLED: "false" } });
    expect((await off.handle(post(off.cookie))).status).toBe(503);
    expect(streamCalls(provider) + streamCalls(off.provider)).toBe(0);
  });

  it("answers a provider failure before the first event with an ordinary HTTP error, not a stream", async () => {
    const { handle, cookie, logs } = setup({ script: [{ step: "fail", kind: "rate-limited" }] });
    const r = await handle(post(cookie));
    expect(r.status).toBe(503);
    expect(r.headers.get("content-type")).toContain("application/json");
    expect(await r.json()).toMatchObject({ error: { code: "provider-rate-limited" } });
    expect(logs[0]).toMatchObject({ outcome: "provider-rate-limited" });
  });

  it("sends a failure after the stream started as one error event, after the text already sent", async () => {
    const { handle, cookie, logs } = setup({ script: [{ step: "activity" }, { step: "text", text: "partial " }, { step: "fail", kind: "overloaded" }] });
    const messages = await events(await handle(post(cookie)));
    expect(types(messages)).toEqual(["start", "delta", "error"]);
    expect(JSON.parse(messages[2]?.data ?? "")).toMatchObject({ type: "error", error: { code: "provider-unavailable", requestId: "req-1" } });
    expect(logs[0]).toMatchObject({ status: 200, outcome: "provider-overloaded", stream: true });
  });

  it("stops the provider when the client disconnects, logs it once, and releases the lease after", async () => {
    const store = createLimiterStore();
    const { handle, cookie, provider, logs } = setup({ store, script: [{ step: "activity" }, { step: "text", text: "a" }, { step: "hang" }] });
    const r = await handle(post(cookie));
    const reader = r.body?.getReader();
    if (!reader) throw new Error("no body");
    const decoder = new TextDecoder();
    let seen = "";
    while (!seen.includes("event: delta")) seen += decoder.decode((await reader.read()).value, { stream: true });
    await reader.cancel();
    await vi.waitFor(() => expect("closedStreams" in provider && typeof provider.closedStreams === "function" ? provider.closedStreams() : 0).toBe(1));
    expect(logs).toEqual([expect.objectContaining({ outcome: "client-disconnected", stream: true })]);
    // The lease is free again: the next request from the same code is not "busy".
    const next = setup({ store, script: [{ step: "final", output: "auto" }] });
    await vi.waitFor(async () => expect((await next.handle(post(cookie))).status).toBe(200));
  });

  it("holds the lease while a stream runs, so a second request for the same code is busy", async () => {
    const store = createLimiterStore();
    const first = setup({ store, script: [{ step: "activity" }, { step: "hang" }] });
    const r = await first.handle(post(first.cookie));
    expect(r.status).toBe(200);
    const second = setup({ store });
    const busy = await second.handle(post(second.cookie));
    expect(busy.status).toBe(429);
    expect(await busy.json()).toMatchObject({ error: { code: "busy" } });
    await r.body?.cancel();
  });

  it("reads the provider only as fast as the client reads the response (backpressure)", async () => {
    let pulled = 0;
    const provider: LlmProvider = {
      id: "counting",
      generate: () => Promise.reject(new Error("not used")),
      async *stream() {
        for (let i = 0; i < 1_000; i += 1) {
          pulled += 1;
          yield i === 0 ? { type: "activity" } : { type: "text", text: "x" };
        }
      },
    };
    const { handle, cookie } = setup({ provider });
    const r = await handle(post(cookie));
    const reader = r.body?.getReader();
    if (!reader) throw new Error("no body");
    await reader.read(); // start
    await reader.read(); // first delta
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(pulled).toBeLessThan(10);
    await reader.cancel();
  });

  it("releases the lease even when the provider's stream cleanup throws (final M5 review)", async () => {
    const store = createLimiterStore();
    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown) => unhandled.push(reason);
    process.on("unhandledRejection", onUnhandled);
    try {
      const provider: LlmProvider = {
        id: "throwing-cleanup",
        generate: () => Promise.reject(new Error("not used")),
        async *stream() {
          try {
            yield { type: "activity" };
            yield { type: "text", text: "done" };
            yield { type: "final", output: { model: "test-provider", text: "done", stopReason: "end", usage: { inputTokens: 1, outputTokens: 1, cacheReadInputTokens: null, cacheWriteInputTokens: null }, providerRequestId: null } };
          } finally {
            // The point of this test: closing the stream (return()) rejects.
            throw new Error("provider cleanup failed");
          }
        },
      };
      const first = setup({ store, provider });
      expect(types(await events(await first.handle(post(first.cookie))))).toEqual(["start", "delta", "done"]);
      const second = setup({ store, script: [{ step: "final", output: "auto" }] });
      await vi.waitFor(async () => expect((await second.handle(post(second.cookie))).status).toBe(200));
      for (let i = 0; i < 5; i += 1) await new Promise((resolve) => setImmediate(resolve));
    } finally {
      process.off("unhandledRejection", onUnhandled);
    }
    expect(unhandled).toEqual([]);
  });

  it("publishes the streaming capability only while execution is available", async () => {
    const config = parseServerConfig(ENV);
    expect(config.enabled && config.config.policy.streamingEnabled).toBe(true);
    expect(parseServerConfig({ ...ENV, LLM_STREAMING_ENABLED: "TRUE" })).toMatchObject({ enabled: true, config: { policy: { streamingEnabled: false } } });
  });
});
// #endregion
