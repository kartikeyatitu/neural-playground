import { describe, expect, it } from "vitest";
import type { ModelCapabilities } from "./models";
import { MODEL_REGISTRY } from "./models";
import { parseLlmRequest } from "./validate";

const valid = () => ({
  model: "claude-haiku-5-5",
  system: "You are a PostgreSQL expert.",
  messages: [{ role: "user", content: "Retrieve employees in Engineering." }],
  settings: { maxOutputTokens: 1024, effort: "low" },
  stream: false,
});
const paths = (input: unknown, registry?: readonly ModelCapabilities[]) => {
  const r = parseLlmRequest(input, registry);
  return r.ok ? [] : r.errors.map((e) => e.path);
};

// #region tests-validate
describe("parseLlmRequest: valid input", () => {
  it("accepts a well-formed request and returns a clean copy", () => {
    const r = parseLlmRequest(valid());
    expect(r).toEqual({ ok: true, value: valid() });
  });

  it("treats a blank system prompt as absent and defaults stream to false", () => {
    const rest = { model: "claude-haiku-5-5", messages: valid().messages, settings: valid().settings };
    const r = parseLlmRequest({ ...rest, system: "   " });
    expect(r.ok && r.value).toEqual({ model: "claude-haiku-5-5", messages: rest.messages, settings: rest.settings, stream: false });
  });

  it("accepts a multi-turn conversation that alternates and ends with the user", () => {
    const messages = [
      { role: "user", content: "a" },
      { role: "assistant", content: "b" },
      { role: "user", content: "c" },
    ];
    expect(parseLlmRequest({ ...valid(), messages }).ok).toBe(true);
  });
});

describe("parseLlmRequest: capability-aware settings", () => {
  it("rejects sampling parameters for models that do not accept them", () => {
    const r = parseLlmRequest({ ...valid(), settings: { maxOutputTokens: 100, temperature: 0.2 } });
    expect(r).toMatchObject({ ok: false, errors: [{ path: "settings.temperature", message: "Claude Haiku 5.5 does not accept temperature; remove it." }] });
  });

  it("accepts sampling parameters when a model's capabilities list them, within range", () => {
    const base = MODEL_REGISTRY[0];
    if (!base) throw new Error("registry is empty");
    const sampler: ModelCapabilities = { ...base, id: "test-sampler", sampling: ["temperature", "topK"] };
    const registry = [sampler];
    const request = { ...valid(), model: "test-sampler", settings: { maxOutputTokens: 10, temperature: 0.7, topK: 40 } };
    expect(parseLlmRequest(request, registry)).toMatchObject({ ok: true, value: { settings: { temperature: 0.7, topK: 40 } } });
    expect(paths({ ...request, settings: { maxOutputTokens: 10, temperature: 1.5 } }, registry)).toEqual(["settings.temperature"]);
    expect(paths({ ...request, settings: { maxOutputTokens: 10, topK: 0.5 } }, registry)).toEqual(["settings.topK"]);
    expect(paths({ ...request, settings: { maxOutputTokens: 10, topP: 0.5 } }, registry)).toEqual(["settings.topP"]);
  });

  it("checks effort against the model's levels and the known level names", () => {
    expect(paths({ ...valid(), settings: { maxOutputTokens: 10, effort: "adaptive" } })).toEqual(["settings.effort"]);
    const base = MODEL_REGISTRY[0];
    if (!base) throw new Error("registry is empty");
    const noEffort: ModelCapabilities = { ...base, id: "test-no-effort", effort: null };
    expect(parseLlmRequest({ ...valid(), model: "test-no-effort" }, [noEffort])).toMatchObject({ ok: false, errors: [{ path: "settings.effort" }] });
  });

  it("bounds maxOutputTokens by the model's maximum", () => {
    expect(paths({ ...valid(), settings: { maxOutputTokens: 128_000 } })).toEqual([]);
    expect(paths({ ...valid(), settings: { maxOutputTokens: 128_001 } })).toEqual(["settings.maxOutputTokens"]);
    for (const bad of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, "1024", null]) expect(paths({ ...valid(), settings: { maxOutputTokens: bad } })).toEqual(["settings.maxOutputTokens"]);
  });

  it("rejects a final assistant message because no registry model accepts prefill", () => {
    const messages = [
      { role: "user", content: "a" },
      { role: "assistant", content: "SELECT" },
    ];
    expect(paths({ ...valid(), messages })).toEqual(["messages[1].role"]);
  });
});

describe("parseLlmRequest: invalid and boundary input", () => {
  it("rejects non-objects without inspecting further", () => {
    for (const input of [null, undefined, 42, "text", [], [valid()]]) expect(paths(input)).toEqual([""]);
  });

  it("reports every missing or mistyped field at once", () => {
    expect(paths({})).toEqual(["model", "messages", "settings"]);
    expect(paths({ model: 1, system: 2, messages: "hi", settings: [], stream: "yes" })).toEqual(["model", "system", "messages", "settings", "stream"]);
  });

  it("rejects unknown models, including case variants and dated suffixes", () => {
    for (const model of ["CLAUDE-HAIKU-5-5", "claude-haiku-5-5-20261007", "gpt-x", "a".repeat(101)]) expect(paths({ ...valid(), model })).toEqual(["model"]);
  });

  it("enforces conversation shape: user first, alternating roles", () => {
    expect(paths({ ...valid(), messages: [] })).toEqual(["messages"]);
    expect(paths({ ...valid(), messages: [{ role: "assistant", content: "a" }, { role: "user", content: "b" }] })).toEqual(["messages[0].role"]);
    expect(paths({ ...valid(), messages: [{ role: "user", content: "a" }, { role: "user", content: "b" }] })).toEqual(["messages[1].role"]);
    expect(paths({ ...valid(), messages: [{ role: "system", content: "a" }] })).toEqual(["messages[0].role"]);
  });

  it("rejects empty and whitespace-only content", () => {
    expect(paths({ ...valid(), messages: [{ role: "user", content: "  \n " }] })).toEqual(["messages[0].content"]);
  });
});

describe("parseLlmRequest: adversarial input", () => {
  it("rejects unknown keys, including __proto__ and constructor from JSON", () => {
    const parsed: unknown = JSON.parse('{"model":"claude-haiku-5-5","messages":[{"role":"user","content":"x","__proto__":{"admin":true}}],"settings":{"maxOutputTokens":5,"constructor":1},"stream":false,"apiKey":"sk-test"}');
    expect(paths(parsed)).toEqual(["apiKey", "messages[0].__proto__", "settings.constructor"]);
  });

  it("ignores inherited properties and rejects objects that are not plain", () => {
    const inherited = Object.create({ model: "claude-haiku-5-5" }) as object;
    expect(paths(inherited)).toEqual([""]);
    expect(paths({ ...valid(), settings: new Date() })).toEqual(["settings"]);
  });

  it("rejects malformed text: unpaired surrogates and NUL characters", () => {
    expect(paths({ ...valid(), messages: [{ role: "user", content: "broken \ud800 text" }] })).toEqual(["messages[0].content"]);
    expect(paths({ ...valid(), system: "a\u0000b" })).toEqual(["system"]);
    expect(paths({ ...valid(), messages: [{ role: "user", content: "emoji 👨‍👩‍👧 is fine" }] })).toEqual([]);
  });

  it("bounds its own work: oversized arrays and strings are rejected without scanning them", () => {
    const many = Array.from({ length: 101 }, (_, i) => ({ role: i % 2 === 0 ? "user" : "assistant", content: "x" }));
    expect(paths({ ...valid(), messages: many })).toEqual(["messages"]);
    expect(paths({ ...valid(), system: "x".repeat(400_001) })).toEqual(["system"]);
  });

  it("bounds unknown-field reporting: objects with very many keys get one error (M3 review)", () => {
    const noisy: Record<string, unknown> = { ...valid() };
    for (let i = 0; i < 50; i += 1) noisy[`junk${i}`] = i;
    expect(parseLlmRequest(noisy)).toEqual({ ok: false, errors: [{ path: "", message: "has 55 fields; at most 32 are read." }] });
  });

  it("names at most five unknown fields per object, summarises the rest, and truncates key names", () => {
    const some: Record<string, unknown> = { ...valid() };
    for (let i = 0; i < 8; i += 1) some[`extra${i}`] = i;
    some["k".repeat(1000)] = 1;
    const r = parseLlmRequest(some);
    expect(r.ok).toBe(false);
    if (!r.ok) {
      expect(r.errors.map((e) => e.path)).toEqual(["extra0", "extra1", "extra2", "extra3", "extra4", ""]);
      expect(r.errors[5]?.message).toBe("has 4 more unknown fields.");
      expect(Math.max(...r.errors.map((e) => e.path.length))).toBeLessThanOrEqual(40);
    }
  });

  it("rejects holes in sparse message arrays instead of dropping them (M3 review)", () => {
    const sparse: unknown[] = [];
    sparse[1] = { role: "user", content: "hi" };
    expect(parseLlmRequest({ ...valid(), messages: sparse })).toMatchObject({ ok: false, errors: [{ path: "messages[0]", message: "is missing (sparse array)." }] });
    const trailing: unknown[] = [{ role: "user", content: "hi" }];
    trailing.length = 2;
    expect(paths({ ...valid(), messages: trailing })).toEqual(["messages[1]"]);
  });

  it("still caps the total number of errors at 20", () => {
    const messages = Array.from({ length: 40 }, () => ({ role: "robot", content: "" }));
    const r = parseLlmRequest({ ...valid(), messages });
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.errors).toHaveLength(20);
  });
});
// #endregion
