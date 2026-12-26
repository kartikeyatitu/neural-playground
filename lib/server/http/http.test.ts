import { describe, expect, it, vi } from "vitest";
import { clientKey, isJsonContentType, isSameOrigin, parseJson, readBoundedText } from "./request";
import { ERROR_STATUS, errorResponse, jsonResponse, llmError } from "./response";

const URL_ = "https://playground.example/api/llm/generate";
/** A body delivered in chunks, with no Content-Length (as with chunked transfer encoding). */
function streamed(chunks: readonly string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  let i = 0;
  return new ReadableStream({
    pull(controller) {
      const chunk = chunks[i];
      i += 1;
      if (chunk === undefined) controller.close();
      else controller.enqueue(encoder.encode(chunk));
    },
  });
}
const post = (body: BodyInit | null, headers: Record<string, string> = {}) => new Request(URL_, { method: "POST", body, headers, duplex: "half" } as RequestInit);

// #region tests-http
describe("bounded body reading", () => {
  it("reads a body within the limit", async () => {
    expect(await readBoundedText(post('{"a":1}'), 100)).toEqual({ ok: true, text: '{"a":1}' });
  });

  it("refuses early when Content-Length already declares too much", async () => {
    expect(await readBoundedText(post("x", { "content-length": "999999" }), 100)).toMatchObject({ ok: false, code: "payload-too-large" });
    expect(await readBoundedText(post("x", { "content-length": "ten" }), 100)).toMatchObject({ ok: false, code: "invalid-request" });
  });

  it("counts the actual bytes when Content-Length is missing", async () => {
    expect(await readBoundedText(post(streamed(["a".repeat(60), "b".repeat(60)])), 100)).toMatchObject({ ok: false, code: "payload-too-large" });
    expect(await readBoundedText(post(streamed(["a".repeat(50), "b".repeat(50)])), 100)).toEqual({ ok: true, text: "a".repeat(50) + "b".repeat(50) });
  });

  it("counts bytes, not characters: multi-byte UTF-8 is measured in bytes", async () => {
    // 34 emoji = 136 bytes, though only 68 UTF-16 units.
    expect(await readBoundedText(post(streamed(["😀".repeat(34)])), 100)).toMatchObject({ ok: false, code: "payload-too-large" });
  });

  it("rejects invalid UTF-8", async () => {
    const bad = new Request(URL_, { method: "POST", body: new Uint8Array([0x7b, 0xff, 0x7d]) });
    expect(await readBoundedText(bad, 100)).toMatchObject({ ok: false, code: "invalid-request" });
  });

  it("abandons a body that does not arrive within the upload deadline, and cancels the stream", async () => {
    vi.useFakeTimers();
    try {
      let cancelled = false;
      const stalled = new ReadableStream<Uint8Array>({
        start(c) {
          c.enqueue(new TextEncoder().encode('{"model":'));
        },
        cancel() {
          cancelled = true;
        },
      });
      const pending = readBoundedText(post(stalled), 1_000, { timeoutMs: 5_000 });
      await vi.advanceTimersByTimeAsync(5_000);
      expect(await pending).toMatchObject({ ok: false, code: "timeout" });
      expect(cancelled).toBe(true);
      expect(vi.getTimerCount()).toBe(0);
      expect(await readBoundedText(post("{}"), 1_000, { timeoutMs: 0 })).toMatchObject({ ok: false, code: "timeout" });
    } finally {
      vi.useRealTimers();
    }
  });

  it("stops reading when the client cancels, and reports a broken stream without throwing", async () => {
    const controller = new AbortController();
    let cancelled = false;
    const slow = new ReadableStream<Uint8Array>({
      pull: () => new Promise(() => undefined),
      cancel() {
        cancelled = true;
      },
    });
    const pending = readBoundedText(post(slow), 1_000, { signal: controller.signal });
    controller.abort();
    expect(await pending).toMatchObject({ ok: false, code: "cancelled" });
    expect(cancelled).toBe(true);
    const aborted = new AbortController();
    aborted.abort();
    expect(await readBoundedText(post("{}"), 1_000, { signal: aborted.signal })).toMatchObject({ ok: false, code: "cancelled" });
    const broken = new ReadableStream<Uint8Array>({
      start(c) {
        c.error(new Error("connection reset"));
      },
    });
    expect(await readBoundedText(post(broken), 1_000)).toMatchObject({ ok: false, code: "invalid-request" });
  });

  it("parses JSON without throwing", () => {
    expect(parseJson('{"a":1}')).toEqual({ ok: true, value: { a: 1 } });
    expect(parseJson("{oops")).toEqual({ ok: false });
    expect(parseJson("")).toEqual({ ok: false });
  });
});

describe("request guards", () => {
  it("accepts only application/json, optionally with charset=utf-8", () => {
    expect(isJsonContentType(post("{}", { "content-type": "application/json" }))).toBe(true);
    expect(isJsonContentType(post("{}", { "content-type": "Application/JSON; charset=UTF-8" }))).toBe(true);
    for (const type of ["text/plain", "application/x-www-form-urlencoded", "multipart/form-data", "application/json; charset=latin1", "application/jsonp"]) expect(isJsonContentType(post("{}", { "content-type": type })), type).toBe(false);
    expect(isJsonContentType(new Request(URL_, { method: "POST" }))).toBe(false);
  });

  it("accepts same-origin requests and rejects cross-site ones", () => {
    expect(isSameOrigin(post("{}", { origin: "https://playground.example", "sec-fetch-site": "same-origin" }), [])).toBe(true);
    expect(isSameOrigin(post("{}", { origin: "https://evil.example" }), [])).toBe(false);
    expect(isSameOrigin(post("{}", { origin: "https://playground.example", "sec-fetch-site": "cross-site" }), [])).toBe(false);
    expect(isSameOrigin(post("{}", { origin: "https://playground.example", "sec-fetch-site": "same-site" }), [])).toBe(false);
    expect(isSameOrigin(post("{}"), [])).toBe(false);
    expect(isSameOrigin(post("{}", { origin: "https://custom.example" }), ["https://custom.example"])).toBe(true);
    expect(isSameOrigin(post("{}", { origin: "null" }), [])).toBe(false);
  });

  it("derives a bounded client key from x-forwarded-for", () => {
    expect(clientKey(post(null, { "x-forwarded-for": "203.0.113.7, 10.0.0.1" }))).toBe("ip:203.0.113.7");
    expect(clientKey(post(null, { "x-forwarded-for": "<script>" }))).toBe("ip:unknown");
    expect(clientKey(post(null))).toBe("ip:unknown");
  });
});

describe("responses", () => {
  it("are uncacheable JSON with a request id", async () => {
    const r = jsonResponse({ ok: true }, 200, "req-1");
    expect(r.headers.get("cache-control")).toBe("no-store");
    expect(r.headers.get("x-request-id")).toBe("req-1");
    expect(r.headers.get("x-content-type-options")).toBe("nosniff");
    expect(await r.json()).toEqual({ ok: true });
  });

  it("map error codes to statuses and add Retry-After in whole seconds", async () => {
    const r = errorResponse(llmError("rate-limited", "Slow down.", { retryAfterMs: 1_200 }), "req-2");
    expect(r.status).toBe(429);
    expect(r.headers.get("retry-after")).toBe("2");
    expect(await r.json()).toEqual({ error: { code: "rate-limited", message: "Slow down.", retryable: true, retryAfterMs: 1_200, requestId: "req-2" } });
    expect(errorResponse(llmError("busy", "Busy."), "r", { status: 503 }).status).toBe(503);
    expect([ERROR_STATUS["payload-too-large"], ERROR_STATUS["unsupported-media-type"], ERROR_STATUS.timeout, ERROR_STATUS.disabled]).toEqual([413, 415, 504, 503]);
  });
});
// #endregion
