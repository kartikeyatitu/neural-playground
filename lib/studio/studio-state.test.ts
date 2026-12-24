import { describe, expect, it } from "vitest";
import { STUDIO_EXAMPLE } from "../../content/prompt-engineering/studio-presets";
import { DEFAULT_POLICY } from "../llm/policy";
import { parseLlmRequest } from "../llm/validate";
import { buildStudioRequest, deriveStudioView, describePath, initialStudioState, planRun, studioReducer, type StudioAction, type StudioState } from "./studio-state";

const start = () => initialStudioState(DEFAULT_POLICY.defaultModel);
const apply = (state: StudioState, ...actions: StudioAction[]) => actions.reduce(studioReducer, state);

// #region tests-studio-state
describe("Prompt Studio draft and request", () => {
  it("starts from the PostgreSQL example as a valid provider-neutral request", () => {
    const request = buildStudioRequest(start());
    expect(request).toEqual({
      model: "claude-haiku-5-5",
      system: STUDIO_EXAMPLE.system,
      messages: [{ role: "user", content: STUDIO_EXAMPLE.user }],
      settings: { maxOutputTokens: 1024 },
      stream: false,
    });
    expect(parseLlmRequest(request).ok).toBe(true);
  });

  it("never includes sampling parameters, and sends effort only when chosen", () => {
    expect(JSON.stringify(buildStudioRequest(start()))).not.toMatch(/temperature|topP|topK/);
    expect(buildStudioRequest(apply(start(), { type: "effort", effort: "low" })).settings).toEqual({ maxOutputTokens: 1024, effort: "low" });
  });

  it("omits a removed or blank system message", () => {
    expect(buildStudioRequest(apply(start(), { type: "removeSystem" }))).not.toHaveProperty("system");
    expect(buildStudioRequest(apply(start(), { type: "system", content: "  " }))).not.toHaveProperty("system");
  });

  it("keeps non-numeric output-token text as typed, so validation reports it", () => {
    expect(buildStudioRequest(apply(start(), { type: "maxOutputTokens", value: "1e3" })).settings).toEqual({ maxOutputTokens: "1e3" });
    expect(buildStudioRequest(apply(start(), { type: "maxOutputTokens", value: " 256 " })).settings).toEqual({ maxOutputTokens: 256 });
  });
});

describe("Prompt Studio reducer", () => {
  it("adds messages with alternating roles and stable, unique ids", () => {
    const s = apply(start(), { type: "add" }, { type: "add" }, { type: "remove", id: "m2" }, { type: "add" });
    expect(s.messages.map((m) => [m.id, m.role])).toEqual([
      ["m1", "user"],
      ["m3", "user"],
      ["m4", "assistant"],
    ]);
    expect(s.announcement).toBe("Assistant message added as message 3.");
  });

  it("moves and removes with announcements that say exactly what happened", () => {
    const s = apply(start(), { type: "add" });
    expect(apply(s, { type: "move", id: "m2", direction: -1 }).announcement).toBe("Message 2 moved to position 1 of 2.");
    expect(apply(s, { type: "move", id: "m1", direction: -1 }).announcement).toBe("Message 1 cannot move further.");
    expect(apply(s, { type: "remove", id: "m1" }).announcement).toBe("Message 1 removed. 1 message left.");
  });

  it("removes and restores the system message", () => {
    const removed = apply(start(), { type: "removeSystem" });
    expect(removed.system).toBeNull();
    expect(apply(removed, { type: "addSystem" }).system).toBe("");
    expect(apply(start(), { type: "addSystem" }).system).toBe(STUDIO_EXAMPLE.system);
  });

  it("keeps a chosen effort the new model supports and otherwise returns to its default", () => {
    const s = apply(start(), { type: "effort", effort: "high" }, { type: "model", model: "claude-sonnet-5-6" });
    expect(s.effort).toBe("high");
    expect(apply(start(), { type: "effort", effort: "high" }, { type: "model", model: "unknown-model" }).effort).toBeNull();
  });

  it("resets to the example", () => {
    const s = apply(start(), { type: "add" }, { type: "removeSystem" }, { type: "reset", defaultModel: "claude-haiku-5-5" });
    expect({ ...s, announcement: "" }).toEqual(start());
    expect(s.announcement).toBe("Example request restored.");
  });
});

describe("Prompt Studio runs (no network in this milestone)", () => {
  it("blocks a valid request because model execution is off, and produces no response", () => {
    const s = apply(start(), { type: "run", policy: DEFAULT_POLICY });
    expect(s.lastRun?.outcome).toEqual({ kind: "blocked", reason: "Model execution is not available yet." });
    expect(s.announcement).toBe("Not sent. Model execution is not available yet.");
    expect(Object.keys(s.lastRun ?? {})).toEqual(["outcome", "requestJson"]);
  });

  it("sends only when the server says execution is available and the browser is signed in", () => {
    expect(planRun(start(), DEFAULT_POLICY)).toEqual({ kind: "local", outcome: { kind: "blocked", reason: "Model execution is not available yet." } });
    const available = apply(start(), { type: "execution", status: { executionAvailable: true, signedIn: false } });
    expect(planRun(available, DEFAULT_POLICY)).toEqual({ kind: "local", outcome: { kind: "access-required", message: "Sign in with an access code to run prompts." } });
    const signedIn = apply(start(), { type: "execution", status: { executionAvailable: true, signedIn: true } });
    expect(planRun(signedIn, DEFAULT_POLICY)).toEqual({ kind: "send", body: buildStudioRequest(signedIn) });
  });

  it("reports validation and limit errors before anything else", () => {
    const signedIn = apply(start(), { type: "execution", status: { executionAvailable: true, signedIn: true } });
    const blank = apply(signedIn, { type: "edit", id: "m1", content: " " }, { type: "run", policy: DEFAULT_POLICY });
    expect(blank.lastRun?.outcome).toEqual({ kind: "invalid", errors: [{ path: "messages[0].content", message: "is empty." }] });
    expect(planRun(apply(signedIn, { type: "maxOutputTokens", value: "4096" }), DEFAULT_POLICY)).toEqual({ kind: "local", outcome: { kind: "invalid", errors: [{ path: "settings.maxOutputTokens", message: "maxOutputTokens can be at most 2048." }] } });
    expect(planRun(apply(signedIn, { type: "add" }), DEFAULT_POLICY).kind).toBe("local");
  });

  it("tracks one in-flight run and records the server's outcome", () => {
    const signedIn = apply(start(), { type: "execution", status: { executionAvailable: true, signedIn: true } });
    const sending = apply(signedIn, { type: "run", policy: DEFAULT_POLICY });
    expect(sending.lastRun?.outcome).toEqual({ kind: "submitting" });
    expect(apply(sending, { type: "run", policy: DEFAULT_POLICY })).toBe(sending);
    const limited = apply(sending, { type: "remote", outcome: { kind: "rate-limited", message: "Slow down.", retryAfterSeconds: 6 } });
    expect(limited.lastRun?.outcome).toMatchObject({ kind: "rate-limited", retryAfterSeconds: 6 });
    expect(limited.announcement).toBe("Rate limited. Try again in 6 seconds.");
    expect(apply(limited, { type: "remote", outcome: { kind: "cancelled" } })).toBe(limited);
  });

  it("drops the signed-in state when the server says access is required", () => {
    const signedIn = apply(start(), { type: "execution", status: { executionAvailable: true, signedIn: true } }, { type: "run", policy: DEFAULT_POLICY });
    const expired = apply(signedIn, { type: "remote", outcome: { kind: "access-required", message: "Sign in." } });
    expect(expired.execution).toEqual({ executionAvailable: true, signedIn: false });
  });
});

describe("Prompt Studio view", () => {
  it("derives capability-aware settings from the registry and the policy", () => {
    const view = deriveStudioView(start(), DEFAULT_POLICY);
    expect(view.model?.displayName).toBe("Claude Haiku 5.5");
    expect(view.effortOptions).toEqual(["low", "medium", "high"]);
    expect(view.effectiveEffort).toBe("medium");
    expect(view.maxOutputCap).toBe(2048);
    expect(view.controls.filter((c) => !c.available).map((c) => c.setting)).toEqual(["temperature", "topP", "topK"]);
  });

  it("shows no errors before the first run, and marks the outcome stale once the draft changes", () => {
    const edited = apply(start(), { type: "edit", id: "m1", content: "" });
    expect(deriveStudioView(edited, DEFAULT_POLICY).errors).toEqual([]);
    const ran = apply(edited, { type: "run", policy: DEFAULT_POLICY });
    const view = deriveStudioView(ran, DEFAULT_POLICY);
    expect(view).toMatchObject({ status: "invalid", stale: false });
    expect(view.errors.map((e) => e.path)).toEqual(["messages[0].content"]);
    expect(deriveStudioView(apply(ran, { type: "edit", id: "m1", content: "fixed" }), DEFAULT_POLICY)).toMatchObject({ status: "invalid", stale: true, errors: [] });
  });

  it("counts input characters as code points across the system and messages", () => {
    const s = apply(start(), { type: "system", content: "😀😀" }, { type: "edit", id: "m1", content: "abc" });
    expect(deriveStudioView(s, DEFAULT_POLICY).inputCharacters).toBe(5);
  });

  it("names error paths in words", () => {
    expect(["messages[1].content", "system", "settings.maxOutputTokens", "settings.unknown", "messages", "model", "stream"].map(describePath)).toEqual([
      "Message 2",
      "System message",
      "Maximum output tokens",
      "settings.unknown",
      "Messages",
      "Model",
      "Request",
    ]);
  });
});
// #endregion
