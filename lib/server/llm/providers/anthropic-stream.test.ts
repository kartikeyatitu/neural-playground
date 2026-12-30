import { describe, expect, it, vi } from "vitest";
import type { LlmRequest } from "../../../llm/contract";
import { findModel } from "../../../llm/models";
import { effectiveEffort } from "../../../llm/policy";
import { ProviderError, type ProviderStreamCall, type ProviderStreamEvent } from "../provider";
import { ANTHROPIC_API_URL, createAnthropicMessagesApi, createAnthropicProvider, type MessagesApi } from "./anthropic";
import { createAnthropicStreamMapper, toAnthropicRequest, toAnthropicStreamRequest } from "./anthropic-mapping";

const HAIKU = findModel("claude-haiku-5-5");
if (!HAIKU) throw new Error("missing model");
const MODEL = HAIKU;
const KEY = "sk-ant-test-0000000000000000000000000000";
const request: LlmRequest = { model: "claude-haiku-5-5", system: "You are a PostgreSQL expert.", messages: [{ role: "user", content: "Retrieve employees in Engineering." }], settings: { maxOutputTokens: 512, effort: "low" }, stream: true };
const call = (over: Partial<ProviderStreamCall> = {}): ProviderStreamCall => ({ request, model: MODEL, effort: effectiveEffort(request, MODEL), signal: new AbortController().signal, timeoutMs: 21_500, idleTimeoutMs: 15_000, ...over });

/** A realistic event sequence: thinking display omitted (empty thinking delta + signature), then text. */
const EVENTS: unknown[] = [
  { type: "message_start", message: { id: "msg_1", type: "message", role: "assistant", model: "claude-haiku-5-5", content: [], stop_reason: null, usage: { input_tokens: 85, output_tokens: 1, cache_read_input_tokens: null, cache_creation_input_tokens: null } } },
  { type: "ping" },
  { type: "content_block_start", index: 0, content_block: { type: "thinking", thinking: "", signature: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "signature_delta", signature: "EqQBCgIYAhIM" } },
  { type: "content_block_stop", index: 0 },
  { type: "content_block_start", index: 1, content_block: { type: "text", text: "" } },
  { type: "content_block_delta", index: 1, delta: { type: "text_delta", text: "SELECT id, name " } },
  { type: "content_block_delta", index: 1, delta: { type: "text_delta", text: "FROM employees WHERE department = 'Engineering';" } },
  { type: "content_block_stop", index: 1 },
  { type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 27 } },
  { type: "message_stop" },
];
const TEXT = "SELECT id, name FROM employees WHERE department = 'Engineering';";

function mapAll(events: readonly unknown[], expected = "claude-haiku-5-5") {
  const mapper = createAnthropicStreamMapper(expected, "req_stream_1");
  const out: ProviderStreamEvent[] = [];
  for (const e of events) {
    const r = mapper.push(e);
    if (!r.ok) return { problem: r.problem, out };
    out.push(...r.events);
  }
  return { problem: null, out, finished: mapper.finished() };
}
const texts = (events: readonly ProviderStreamEvent[]) => events.flatMap((e) => (e.type === "text" ? [e.text] : []));

// #region tests-anthropic-stream
describe("Anthropic stream mapping", () => {
  it("streams only text, hides reasoning, and ends with output shaped like a non-streaming response", () => {
    const { problem, out, finished } = mapAll(EVENTS);
    expect(problem).toBeNull();
    expect(finished).toBe(true);
    expect(texts(out)).toEqual(["SELECT id, name ", "FROM employees WHERE department = 'Engineering';"]);
    expect(JSON.stringify(out)).not.toContain("EqQBCgIYAhIM");
    expect(out.at(-1)).toEqual({ type: "final", output: { model: "claude-haiku-5-5", text: TEXT, stopReason: "end", usage: { inputTokens: 85, outputTokens: 27, cacheReadInputTokens: null, cacheWriteInputTokens: null }, providerRequestId: "req_stream_1" } });
  });

  it("keeps the last cumulative usage report and maps stop reasons", () => {
    const events = [...EVENTS.slice(0, -2), { type: "message_delta", delta: { stop_reason: "max_tokens" }, usage: { output_tokens: 10, input_tokens: 90 } }, { type: "message_delta", delta: {}, usage: { output_tokens: 512 } }, { type: "message_stop" }];
    expect(mapAll(events).out.at(-1)).toMatchObject({ output: { stopReason: "max-tokens", usage: { inputTokens: 90, outputTokens: 512 } } });
  });

  it("invalidates the stream for another model, tool blocks, unknown deltas and broken order", () => {
    const start = EVENTS[0];
    const cases: [unknown[], string][] = [
      [EVENTS, "unexpected-model"],
      [[{ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }], "missing-message-start"],
      [[start, { type: "content_block_start", index: 0, content_block: { type: "tool_use", id: "t", name: "run_sql", input: {} } }], "unexpected-block:tool_use"],
      [[start, { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } }, { type: "content_block_delta", index: 0, delta: { type: "input_json_delta", partial_json: "{" } }], "unexpected-delta:input_json_delta"],
      [[start, { type: "content_block_delta", index: 3, delta: { type: "text_delta", text: "orphan" } }], "malformed-block-delta"],
      [[start, start], "repeated-message-start"],
      [[start, "not an event"], "malformed-event"],
    ];
    for (const [events, problem] of cases) expect(mapAll(events, problem === "unexpected-model" ? "claude-sonnet-5-6" : "claude-haiku-5-5").problem, problem).toBe(problem);
  });

  it("treats ping and event types it does not know as activity, and ignores anything after message_stop", () => {
    const { problem, out } = mapAll([EVENTS[0], { type: "future_event_type", data: 1 }, ...EVENTS.slice(1), { type: "content_block_delta", index: 1, delta: { type: "text_delta", text: "late" } }]);
    expect(problem).toBeNull();
    expect(texts(out).join("")).toBe(TEXT);
  });

  it("builds the streaming request from the same fields as the non-streaming one", () => {
    expect(toAnthropicStreamRequest(call())).toEqual({ ...toAnthropicRequest(call()), stream: true });
  });
});

describe("Anthropic adapter: stream() with an injected API", () => {
  function api(events: readonly unknown[], options: { throwAt?: number; error?: unknown } = {}) {
    const seen: { params: unknown; options: unknown }[] = [];
    let returned = 0;
    const messages: MessagesApi = {
      create: () => Promise.reject(new Error("not used")),
      async stream(params, requestOptions) {
        seen.push({ params, options: requestOptions });
        async function* gen() {
          try {
            for (let i = 0; i < events.length; i += 1) {
              if (options.throwAt === i) throw options.error;
              yield events[i];
            }
          } finally {
            returned += 1;
          }
        }
        return { events: gen(), requestId: "req_stream_1" };
      },
    };
    return { messages, seen, returned: () => returned };
  }
  const collect = async (iterable: AsyncIterable<unknown>) => {
    const out: unknown[] = [];
    for await (const e of iterable) out.push(e);
    return out;
  };

  it("makes one streaming call with no retries and the remaining deadline, and closes the stream", async () => {
    const { messages, seen, returned } = api(EVENTS);
    const out = await collect(createAnthropicProvider(messages).stream(call()));
    expect(out.at(-1)).toMatchObject({ type: "final", output: { text: TEXT } });
    expect(seen).toHaveLength(1);
    expect(seen[0]?.options).toMatchObject({ timeout: 21_500, maxRetries: 0 });
    expect(seen[0]?.params).toMatchObject({ model: "claude-haiku-5-5", max_tokens: 512, output_config: { effort: "low" }, stream: true });
    expect(returned()).toBe(1);
  });

  it("stops reading at message_stop", async () => {
    const { messages } = api([...EVENTS, { type: "content_block_delta", index: 1, delta: { type: "text_delta", text: "never read" } }]);
    expect(JSON.stringify(await collect(createAnthropicProvider(messages).stream(call())))).not.toContain("never read");
  });

  it("refuses an incomplete stream and keeps the provider request id", async () => {
    const { messages } = api(EVENTS.slice(0, -1));
    const error = await collect(createAnthropicProvider(messages).stream(call())).then(() => null, (e: unknown) => e);
    expect(error).toBeInstanceOf(ProviderError);
    expect(error).toMatchObject({ kind: "invalid-response", providerRequestId: "req_stream_1" });
  });
});

describe("Anthropic adapter: stream() through the real SDK and request guard (fake fetch, no network)", () => {
  const sse = (events: readonly unknown[]) => events.map((e) => `event: ${(e as { type: string }).type}\ndata: ${JSON.stringify(e)}\n\n`).join("");
  function fakeFetch(answer: () => Response) {
    const calls: { url: string; init: RequestInit | undefined }[] = [];
    const fetch = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      calls.push({ url: String(input instanceof Request ? input.url : input), init });
      return answer();
    });
    return { fetch, calls };
  }
  const streamResponse = (text: string) => new Response(text, { status: 200, headers: { "content-type": "text/event-stream", "request-id": "req_live_stream" } });

  it("sends exactly one guarded request (no redirects followed) and maps the SDK's stream", async () => {
    const { fetch, calls } = fakeFetch(() => streamResponse(sse(EVENTS)));
    const provider = createAnthropicProvider(createAnthropicMessagesApi(KEY, { fetch }));
    const out: unknown[] = [];
    for await (const e of provider.stream(call())) out.push(e);
    expect(calls).toHaveLength(1);
    expect(calls[0]?.url).toBe(`${ANTHROPIC_API_URL}/v1/messages`);
    expect(calls[0]?.init?.redirect).toBe("error");
    expect(JSON.parse(String(calls[0]?.init?.body))).toMatchObject({ stream: true, max_tokens: 512 });
    expect(out.at(-1)).toMatchObject({ type: "final", output: { text: TEXT, usage: { inputTokens: 85, outputTokens: 27 }, providerRequestId: "req_live_stream" } });
  });

  it("classifies an error event inside the stream by its type, after the text already sent", async () => {
    const error = { type: "error", error: { type: "overloaded_error", message: "Overloaded" } };
    const { fetch } = fakeFetch(() => streamResponse(sse([...EVENTS.slice(0, 8), error])));
    const provider = createAnthropicProvider(createAnthropicMessagesApi(KEY, { fetch }));
    const out: unknown[] = [];
    const thrown = await (async () => {
      for await (const e of provider.stream(call())) out.push(e);
    })().then(() => null, (e: unknown) => e);
    expect(out).toContainEqual({ type: "text", text: "SELECT id, name " });
    expect(thrown).toMatchObject({ kind: "overloaded", providerRequestId: "req_live_stream" });
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("keeps the provider's pings as activity, so a long thinking phase is not mistaken for silence (PR #24 review)", async () => {
    const activityOf = async (events: readonly unknown[]) => {
      const { fetch } = fakeFetch(() => streamResponse(sse(events)));
      let count = 0;
      for await (const e of createAnthropicProvider(createAnthropicMessagesApi(KEY, { fetch })).stream(call())) if (JSON.stringify(e) === '{"type":"activity"}') count += 1;
      return count;
    };
    // Every non-text event is activity: message_start, the ping, 4 thinking-block events, the empty
    // text block start, its stop and message_delta. The SDK's own Stream would drop the ping.
    const baseline = await activityOf(EVENTS);
    expect(baseline).toBe(9);
    const pings = Array.from({ length: 5 }, () => ({ type: "ping" }));
    expect(await activityOf([EVENTS[0], ...pings, ...EVENTS.slice(1)])).toBe(baseline + 5);
  });

  it("refuses a frame that is not JSON as an invalid response, keeping the request id", async () => {
    const { fetch } = fakeFetch(() => streamResponse(sse([EVENTS[0]]) + "event: content_block_delta\ndata: {oops\n\n"));
    const thrown = await (async () => {
      for await (const e of createAnthropicProvider(createAnthropicMessagesApi(KEY, { fetch })).stream(call())) void e;
    })().then(() => null, (e: unknown) => e);
    expect(thrown).toMatchObject({ kind: "invalid-response", providerRequestId: "req_live_stream" });
  });

  it("does not retry an HTTP error before the stream: one request, a classified error", async () => {
    const { fetch } = fakeFetch(() => new Response(JSON.stringify({ type: "error", error: { type: "rate_limit_error", message: "slow down" } }), { status: 429, headers: { "content-type": "application/json", "retry-after": "3" } }));
    const provider = createAnthropicProvider(createAnthropicMessagesApi(KEY, { fetch }));
    const thrown = await (async () => {
      for await (const e of provider.stream(call())) void e;
    })().then(() => null, (e: unknown) => e);
    expect(thrown).toMatchObject({ kind: "rate-limited", retryAfterMs: 3_000 });
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});
// #endregion
