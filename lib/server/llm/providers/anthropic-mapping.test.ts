import { describe, expect, it } from "vitest";
import type { LlmRequest } from "../../../llm/contract";
import { findModel, type ModelCapabilities } from "../../../llm/models";
import { effectiveEffort } from "../../../llm/policy";
import type { ProviderCall } from "../provider";
import { fromAnthropicMessage, toAnthropicRequest } from "./anthropic-mapping";

const model = (id: string): ModelCapabilities => {
  const m = findModel(id);
  if (!m) throw new Error(`missing ${id}`);
  return m;
};
const HAIKU = model("claude-haiku-5-5");
const SONNET = model("claude-sonnet-5-6");
const base: LlmRequest = {
  model: "claude-haiku-5-5",
  system: "You are a PostgreSQL expert.",
  messages: [{ role: "user", content: "Retrieve employees in Engineering." }],
  settings: { maxOutputTokens: 512 },
  stream: false,
};
const call = (request: LlmRequest = base, m: ModelCapabilities = HAIKU): ProviderCall => ({ request, model: m, effort: effectiveEffort(request, m), signal: new AbortController().signal, timeoutMs: 30_000 });

/** An Anthropic Message as the SDK returns it (with the SDK's non-enumerable _request_id). */
function message(over: Record<string, unknown> = {}) {
  const m = {
    id: "msg_01",
    type: "message",
    role: "assistant",
    model: "claude-haiku-5-5",
    content: [{ type: "text", text: "SELECT id, name FROM employees WHERE department = 'Engineering';", citations: null }],
    stop_reason: "end_turn",
    stop_sequence: null,
    stop_details: null,
    container: null,
    diagnostics: null,
    usage: { input_tokens: 31, output_tokens: 18, cache_creation_input_tokens: null, cache_read_input_tokens: null, cache_creation: null, inference_geo: null, output_tokens_details: null, server_tool_use: null, service_tier: "standard", speed: null },
    ...over,
  };
  Object.defineProperty(m, "_request_id", { value: "req_011CXYZ", enumerable: false });
  return m;
}

// #region tests-anthropic-mapping
describe("provider-neutral request -> Anthropic Messages API", () => {
  it("maps the system field, messages, model, output cap and the effective effort", () => {
    expect(toAnthropicRequest(call())).toEqual({
      model: "claude-haiku-5-5",
      max_tokens: 512,
      system: "You are a PostgreSQL expert.",
      messages: [{ role: "user", content: "Retrieve employees in Engineering." }],
      // Omitted in the neutral request, so the model default (medium) is sent explicitly.
      output_config: { effort: "medium" },
      stream: false,
    });
  });

  it("keeps conversation history in order, with assistant turns, and omits an absent system field", () => {
    const history: LlmRequest = {
      model: base.model,
      stream: false,
      messages: [
        { role: "user", content: "List departments." },
        { role: "assistant", content: "SELECT DISTINCT department FROM employees;" },
        { role: "user", content: "Now only Engineering." },
      ],
      settings: { maxOutputTokens: 256, effort: "low" },
    };
    const params = toAnthropicRequest(call(history, SONNET));
    expect(params).not.toHaveProperty("system");
    expect(params.model).toBe("claude-sonnet-5-6");
    expect(params.messages.map((m) => m.role)).toEqual(["user", "assistant", "user"]);
    expect(params.output_config).toEqual({ effort: "low" });
  });

  it("never sends sampling parameters, thinking settings, tools or anything the request did not ask for", () => {
    const withSampling: LlmRequest = { ...base, settings: { maxOutputTokens: 512, temperature: 0.2, topP: 0.9, topK: 5 } };
    const keys = Object.keys(toAnthropicRequest(call(withSampling)));
    expect(keys.sort()).toEqual(["max_tokens", "messages", "model", "output_config", "stream", "system"]);
  });

  it("sends effort only for a level the model supports, and takes the model id from the registry entry", () => {
    const noEffort: ModelCapabilities = { ...HAIKU, id: "claude-haiku-5-5", effort: null };
    expect(toAnthropicRequest({ ...call(), model: noEffort, effort: "high" })).not.toHaveProperty("output_config");
    // The registry entry decides the model sent, whatever string the request carried.
    expect(toAnthropicRequest({ ...call({ ...base, model: "something-else" }) }).model).toBe("claude-haiku-5-5");
  });
});

describe("Anthropic Message -> provider-neutral output", () => {
  it("extracts the text, the provider's usage, stop reason and request id", () => {
    expect(fromAnthropicMessage(message(), "claude-haiku-5-5")).toEqual({
      ok: true,
      output: {
        model: "claude-haiku-5-5",
        text: "SELECT id, name FROM employees WHERE department = 'Engineering';",
        stopReason: "end",
        usage: { inputTokens: 31, outputTokens: 18, cacheReadInputTokens: null, cacheWriteInputTokens: null },
        providerRequestId: "req_011CXYZ",
      },
    });
  });

  it("joins multiple text blocks and never shows thinking or redacted thinking", () => {
    const r = fromAnthropicMessage(
      message({
        content: [
          { type: "thinking", thinking: "", signature: "sig-abc" },
          { type: "text", text: "Part one. ", citations: null },
          { type: "redacted_thinking", data: "opaque" },
          { type: "text", text: "Part two.", citations: null },
        ],
      }),
      "claude-haiku-5-5",
    );
    expect(r).toMatchObject({ ok: true, output: { text: "Part one. Part two." } });
    expect(JSON.stringify(r)).not.toMatch(/sig-abc|opaque|thinking/);
  });

  it("maps stop reasons without mislabelling the ones a text-only request should not produce", () => {
    const stop = (reason: unknown) => {
      const r = fromAnthropicMessage(message({ stop_reason: reason }), "claude-haiku-5-5");
      return r.ok ? r.output.stopReason : null;
    };
    expect(["end_turn", "max_tokens", "refusal", "model_context_window_exceeded", "stop_sequence", "pause_turn", null, 7].map(stop)).toEqual(["end", "max-tokens", "refusal", "other", "other", "other", "other", "other"]);
  });

  it("reports cache tokens when present and null (never zero) when usage fields are missing", () => {
    const cached = fromAnthropicMessage(message({ usage: { input_tokens: 5, output_tokens: 2, cache_read_input_tokens: 1_200, cache_creation_input_tokens: 0 } }), "claude-haiku-5-5");
    expect(cached).toMatchObject({ ok: true, output: { usage: { inputTokens: 5, outputTokens: 2, cacheReadInputTokens: 1_200, cacheWriteInputTokens: 0 } } });
    for (const usage of [undefined, null, {}, { input_tokens: -1, output_tokens: 1.5 }, { input_tokens: "31" }]) {
      expect(fromAnthropicMessage(message({ usage }), "claude-haiku-5-5")).toMatchObject({ ok: true, output: { usage: { inputTokens: null, outputTokens: null, cacheReadInputTokens: null, cacheWriteInputTokens: null } } });
    }
  });

  it("refuses an answer from a model other than the one requested", () => {
    expect(fromAnthropicMessage(message({ model: "claude-opus-5-6" }), "claude-haiku-5-5")).toEqual({ ok: false, problem: "unexpected-model" });
  });

  it("refuses tool calls and other blocks a text-only request cannot produce, and malformed messages", () => {
    expect(fromAnthropicMessage(message({ content: [{ type: "tool_use", id: "t", name: "run_sql", input: {} }] }), "claude-haiku-5-5")).toEqual({ ok: false, problem: "unexpected-block:tool_use" });
    const bad: unknown[] = [null, "text", [], { ...message(), type: "error" }, message({ role: "user" }), message({ content: "text" }), message({ content: [{ type: "text", text: 5 }] }), message({ content: [null] })];
    for (const raw of bad) expect(fromAnthropicMessage(raw, "claude-haiku-5-5").ok).toBe(false);
  });

  it("returns empty text when the model produced only (hidden) thinking, e.g. after reaching max_tokens", () => {
    expect(fromAnthropicMessage(message({ content: [{ type: "thinking", thinking: "", signature: "s" }], stop_reason: "max_tokens" }), "claude-haiku-5-5")).toMatchObject({ ok: true, output: { text: "", stopReason: "max-tokens" } });
  });
});
// #endregion
