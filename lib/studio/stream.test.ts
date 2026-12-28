import { describe, expect, it, vi } from "vitest";
import type { LlmResponse, LlmStreamEvent } from "../llm/contract";
import { encodeLlmStreamEvent, encodeSseFrame } from "../llm/sse";
import { createStreamProtocol, createTextBatcher, parseLlmStreamEvent, sendGenerateStream } from "./stream";
import type { Fetch } from "./transport";

const RESPONSE: LlmResponse = { model: "claude-haiku-5-5", text: "Héllo 😀 world", stopReason: "end", usage: { inputTokens: 85, outputTokens: 27, cacheReadInputTokens: null, cacheWriteInputTokens: null }, timing: { totalMs: 605, timeToFirstTextMs: 210 }, providerRequestId: "req_1" };
const start: LlmStreamEvent = { type: "start", model: "claude-haiku-5-5", requestId: "r-1" };
const deltas: LlmStreamEvent[] = [
  { type: "delta", text: "Héllo " },
  { type: "delta", text: "😀 " },
  { type: "delta", text: "world" },
];
const done: LlmStreamEvent = { type: "done", response: RESPONSE };
const sse = (...events: LlmStreamEvent[]) => events.map(encodeLlmStreamEvent).join("");

/** A streamed HTTP answer whose bytes arrive cut at the given byte offsets. Records cancellation. */
function streamed(text: string, cuts: readonly number[] = [], options: { status?: number; contentType?: string; endAfter?: number } = {}) {
  const bytes = new TextEncoder().encode(text);
  const pieces: Uint8Array[] = [];
  let from = 0;
  for (const cut of [...cuts, bytes.length]) {
    pieces.push(bytes.slice(from, cut));
    from = cut;
  }
  const state = { cancelled: false, pulls: 0 };
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      state.pulls += 1;
      const piece = pieces.shift();
      if (piece === undefined || (options.endAfter !== undefined && state.pulls > options.endAfter)) controller.close();
      else controller.enqueue(piece);
    },
    cancel() {
      state.cancelled = true;
    },
  });
  const response = new Response(body, { status: options.status ?? 200, headers: { "content-type": options.contentType ?? "text/event-stream; charset=utf-8" } });
  return { response, state };
}
const fetchOf = (response: Response): Fetch => vi.fn(async () => response);
const clock = () => {
  let t = 0;
  return () => (t += 10);
};

async function run(response: Response, signal = new AbortController().signal) {
  const texts: string[] = [];
  const starts: string[] = [];
  const outcome = await sendGenerateStream({ stream: true }, fetchOf(response), signal, clock(), { onText: (t) => texts.push(t), onStart: (id) => starts.push(id) });
  return { outcome, texts, starts };
}

// #region tests-stream-client
describe("stream events", () => {
  it("accepts each contract event, checking every field", () => {
    for (const event of [start, ...deltas, done, { type: "error", error: { code: "timeout", message: "Too slow.", retryable: true } } satisfies LlmStreamEvent]) {
      expect(parseLlmStreamEvent({ event: event.type, data: JSON.stringify(event) })).toEqual(event);
    }
  });

  it("rejects mismatched names, malformed JSON, wrong field types and unknown events", () => {
    const bad = [
      { event: "delta", data: JSON.stringify(start) },
      { event: "delta", data: "{not json" },
      { event: "delta", data: JSON.stringify({ type: "delta", text: 42 }) },
      { event: "done", data: JSON.stringify({ type: "done", response: { ...RESPONSE, stopReason: "maybe" } }) },
      { event: "error", data: JSON.stringify({ type: "error", error: { message: "no code" } }) },
      { event: "start", data: JSON.stringify({ type: "start", model: "m" }) },
      { event: "thinking", data: JSON.stringify({ type: "thinking", text: "hidden" }) },
    ];
    for (const message of bad) expect(parseLlmStreamEvent(message), message.data).toBeNull();
  });

  it("maps an unknown error code to internal rather than trusting it", () => {
    expect(parseLlmStreamEvent({ event: "error", data: JSON.stringify({ type: "error", error: { code: "made-up", message: "x", retryable: false } }) })).toMatchObject({ error: { code: "internal" } });
  });
});

describe("stream protocol", () => {
  it("requires one start, then deltas, then exactly one terminal event", () => {
    const p = createStreamProtocol();
    expect(p.accept(start)).toEqual({ kind: "started", requestId: "r-1" });
    for (const d of deltas) expect(p.accept(d).kind).toBe("text");
    expect(p.accept(done)).toEqual({ kind: "terminal", event: done });
    expect(p.accept(deltas[0] ?? start)).toEqual({ kind: "violation", problem: "event after the end" });
  });

  it("rejects a missing or repeated start, and a final text that differs from the deltas", () => {
    expect(createStreamProtocol().accept(deltas[0] ?? start).kind).toBe("violation");
    const twice = createStreamProtocol();
    twice.accept(start);
    expect(twice.accept(start)).toEqual({ kind: "violation", problem: "repeated start" });
    const mismatch = createStreamProtocol();
    mismatch.accept(start);
    mismatch.accept({ type: "delta", text: "something else" });
    expect(mismatch.accept(done)).toEqual({ kind: "violation", problem: "final text differs from the streamed text" });
  });
});

describe("text batching", () => {
  it("coalesces deltas into one delivery per scheduled tick, and flushes on demand", () => {
    const delivered: string[] = [];
    const ticks: (() => void)[] = [];
    const batcher = createTextBatcher((t) => delivered.push(t), (run) => {
      ticks.push(run);
      return () => {
        const i = ticks.indexOf(run);
        if (i >= 0) ticks.splice(i, 1);
      };
    });
    batcher.push("a");
    batcher.push("b");
    batcher.push("");
    expect(ticks).toHaveLength(1);
    ticks[0]?.();
    expect(delivered).toEqual(["ab"]);
    batcher.push("c");
    batcher.flush();
    expect(delivered).toEqual(["ab", "c"]);
    expect(ticks).toHaveLength(0);
    batcher.flush();
    expect(delivered).toEqual(["ab", "c"]);
  });
});

describe("streaming request", () => {
  it("delivers every delta in order and completes with the final response", async () => {
    const { response } = streamed(sse(start, ...deltas, done));
    const { outcome, texts, starts } = await run(response);
    expect(starts).toEqual(["r-1"]);
    expect(texts).toEqual(["Héllo ", "😀 ", "world"]);
    expect(outcome).toMatchObject({ kind: "completed", response: RESPONSE });
  });

  it("decodes UTF-8 characters split across network chunks, at every byte boundary", async () => {
    const text = sse(start, ...deltas, done);
    const length = new TextEncoder().encode(text).length;
    for (let cut = 1; cut < length; cut += 1) {
      const { outcome, texts } = await run(streamed(text, [cut]).response);
      expect(outcome.kind, `cut at byte ${cut}`).toBe("completed");
      expect(texts.join(""), `cut at byte ${cut}`).toBe("Héllo 😀 world");
    }
  });

  it("maps HTTP errors before the stream exactly as for JSON requests", async () => {
    const json = (status: number, code: string, headers: Record<string, string> = {}) => new Response(JSON.stringify({ error: { code, message: `m-${code}`, retryable: true } }), { status, headers: { "content-type": "application/json", ...headers } });
    expect((await run(json(429, "rate-limited", { "retry-after": "6" }))).outcome).toEqual({ kind: "rate-limited", message: "m-rate-limited", retryAfterSeconds: 6, source: "application" });
    expect((await run(json(401, "unauthenticated"))).outcome.kind).toBe("access-required");
    expect((await run(json(502, "provider-unavailable"))).outcome.kind).toBe("provider-unavailable");
    expect((await run(json(503, "disabled"))).outcome.kind).toBe("unavailable");
  });

  it("ends with the error event's outcome, keeping the text that arrived", async () => {
    const { outcome, texts } = await run(streamed(sse(start, deltas[0] ?? start, { type: "error", error: { code: "timeout", message: "The model stopped sending for too long.", retryable: true } })).response);
    expect(texts).toEqual(["Héllo "]);
    expect(outcome).toEqual({ kind: "timed-out", message: "The model stopped sending for too long." });
  });

  it("treats a stream that closes without a terminal event as interrupted", async () => {
    const { outcome, texts } = await run(streamed(sse(start, ...deltas)).response);
    expect(texts).toHaveLength(3);
    expect(outcome).toEqual({ kind: "interrupted", message: "The stream ended before the response was complete." });
    // Also when it breaks off in the middle of a frame.
    const half = sse(start, ...deltas, done);
    expect((await run(streamed(half.slice(0, half.length - 20)).response)).outcome.kind).toBe("interrupted");
  });

  it("stops reading and releases the connection on a malformed or out-of-order event", async () => {
    for (const text of [sse(start) + encodeSseFrame("delta", "{oops") + sse(...deltas, done), sse(...deltas, done), sse(start, start, done)]) {
      // Small pieces, so the server still has data to send when the violation is found.
      const cuts = Array.from({ length: Math.floor(text.length / 20) }, (_, i) => (i + 1) * 20);
      const { response, state } = streamed(text, cuts);
      const { outcome } = await run(response);
      expect(outcome).toEqual({ kind: "interrupted", message: "The server sent an invalid stream." });
      expect(state.cancelled).toBe(true);
    }
  });

  it("ignores comments and event names it does not know", async () => {
    const text = ": keep-alive\n\n" + sse(start) + encodeSseFrame("future-event", "{}") + sse(...deltas, done);
    expect((await run(streamed(text).response)).outcome.kind).toBe("completed");
  });

  it("reports a cancellation as cancelled, keeps earlier text, and releases the reader", async () => {
    const controller = new AbortController();
    let pull = 0;
    let cancelled = false;
    const encoder = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      async pull(c) {
        pull += 1;
        if (pull === 1) c.enqueue(encoder.encode(sse(start, deltas[0] ?? start)));
        else await new Promise<void>((resolve) => controller.signal.addEventListener("abort", () => resolve(), { once: true }));
      },
      cancel() {
        cancelled = true;
      },
    });
    const texts: string[] = [];
    const fetchFn: Fetch = async (_url, init) => {
      const response = new Response(body, { headers: { "content-type": "text/event-stream" } });
      // A real fetch errors its body when the request signal aborts; mimic that.
      init?.signal?.addEventListener("abort", () => void body.cancel().catch(() => undefined), { once: true });
      return response;
    };
    const pending = sendGenerateStream({ stream: true }, fetchFn, controller.signal, clock(), { onText: (t) => texts.push(t) });
    await vi.waitFor(() => expect(texts).toEqual(["Héllo "]));
    controller.abort();
    expect(await pending).toEqual({ kind: "cancelled" });
    expect(cancelled).toBe(true);
  });

  it("is cancelled, not stuck, when the abort lands after fetch resolves but before reading starts (final M5 review)", async () => {
    for (const contentType of ["text/event-stream", "application/json"]) {
      const controller = new AbortController();
      let cancelled = false;
      // A body that never ends and is not errored by the abort, like a fetch that ignores the signal.
      const body = new ReadableStream<Uint8Array>({
        pull: () => new Promise<void>(() => undefined),
        cancel() {
          cancelled = true;
        },
      });
      const fetchFn: Fetch = async () => {
        // Runs after fetch has resolved and before sendGenerateStream resumes.
        queueMicrotask(() => controller.abort());
        return new Response(body, { headers: { "content-type": contentType } });
      };
      const pending = sendGenerateStream({ stream: true }, fetchFn, controller.signal, clock(), { onText: () => undefined });
      const outcome = await Promise.race([pending, new Promise((resolve) => setTimeout(() => resolve("stuck"), 300))]);
      expect(outcome, contentType).toEqual({ kind: "cancelled" });
      expect(cancelled, contentType).toBe(true);
    }
  });

  it("never sends more than one request, and reports an unreachable server", async () => {
    const fetchFn = vi.fn(async () => {
      throw new TypeError("offline");
    });
    expect(await sendGenerateStream({ stream: true }, fetchFn, new AbortController().signal, clock(), { onText: () => undefined })).toEqual({ kind: "unavailable", message: "The server could not be reached." });
    expect(fetchFn).toHaveBeenCalledTimes(1);
  });
});
// #endregion
