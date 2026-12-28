import { describe, expect, it } from "vitest";
import { STUDIO_EXAMPLE } from "../../content/prompt-engineering/studio-presets";
import { DEFAULT_POLICY, executionLimits, type ExecutionLimits } from "../llm/policy";
import { parseLlmRequest } from "../llm/validate";
import { buildStudioRequest, deriveStudioView, describePath, fitDraftToLimits, initialStudioState, planRun, studioPolicy, studioReducer, type StudioAction, type StudioState } from "./studio-state";
import type { ExecutionStatus } from "./transport";

const start = () => initialStudioState(DEFAULT_POLICY.defaultModel);
const apply = (state: StudioState, ...actions: StudioAction[]) => actions.reduce(studioReducer, state);
/** The default policy's limits, as a server with no overrides publishes them: they change nothing. */
const DEFAULT_LIMITS = executionLimits(DEFAULT_POLICY);
/** The proposed M4B activation limits. */
const M4B_LIMITS: ExecutionLimits = { ...DEFAULT_LIMITS, allowedModels: ["claude-haiku-5-5"], defaultModel: "claude-haiku-5-5", allowedEffort: ["low"], maxOutputTokens: 512 };
const available = (signedIn: boolean, limits: ExecutionLimits = DEFAULT_LIMITS): ExecutionStatus => ({ executionAvailable: true, signedIn, limits });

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
    const s = apply(start(), { type: "add" }, { type: "removeSystem" }, { type: "reset" });
    expect({ ...s, announcement: "" }).toEqual(start());
    expect(s.announcement).toBe("Example request restored.");
  });
});

describe("Prompt Studio runs", () => {
  const signedIn = () => apply(start(), { type: "execution", status: available(true) });
  const response = { model: "claude-haiku-5-5", text: "SELECT 1;", stopReason: "end" as const, usage: { inputTokens: 31, outputTokens: 18, cacheReadInputTokens: null, cacheWriteInputTokens: null }, timing: { totalMs: 840, timeToFirstTokenMs: null }, providerRequestId: "req_1" };

  it("blocks a valid request when execution is unavailable, and produces no response", () => {
    const s = apply(start(), { type: "run", policy: DEFAULT_POLICY });
    expect(s.lastRun?.outcome).toEqual({ kind: "blocked", reason: "Model execution is not available yet." });
    expect(s.lastRun?.sent).toBe(false);
    expect(s.announcement).toBe("Not sent. Model execution is not available yet.");
    expect(Object.keys(s.lastRun ?? {}).sort()).toEqual(["id", "outcome", "requestJson", "sent"]);
  });

  it("sends only when the server says execution is available and the browser is signed in", () => {
    expect(planRun(start(), DEFAULT_POLICY)).toEqual({ kind: "local", outcome: { kind: "blocked", reason: "Model execution is not available yet." } });
    const notSignedIn = apply(start(), { type: "execution", status: available(false) });
    expect(planRun(notSignedIn, DEFAULT_POLICY)).toEqual({ kind: "local", outcome: { kind: "access-required", message: "Sign in with an access code to run prompts." } });
    expect(planRun(signedIn(), DEFAULT_POLICY)).toEqual({ kind: "send", body: buildStudioRequest(signedIn()) });
  });

  it("reports validation and limit errors before anything else", () => {
    const blank = apply(signedIn(), { type: "edit", id: "m1", content: " " }, { type: "run", policy: DEFAULT_POLICY });
    expect(blank.lastRun?.outcome).toEqual({ kind: "invalid", errors: [{ path: "messages[0].content", message: "is empty." }] });
    expect(planRun(apply(signedIn(), { type: "maxOutputTokens", value: "4096" }), DEFAULT_POLICY)).toEqual({ kind: "local", outcome: { kind: "invalid", errors: [{ path: "settings.maxOutputTokens", message: "maxOutputTokens can be at most 2048." }] } });
    expect(planRun(apply(signedIn(), { type: "add" }), DEFAULT_POLICY).kind).toBe("local");
  });

  it("generates one run at a time: a second Run while generating is ignored", () => {
    const sending = apply(signedIn(), { type: "run", policy: DEFAULT_POLICY });
    expect(sending.lastRun).toMatchObject({ id: 1, outcome: { kind: "generating" }, sent: true });
    expect(sending.announcement).toBe("Generating. The request was sent.");
    expect(apply(sending, { type: "run", policy: DEFAULT_POLICY })).toBe(sending);
  });

  it("attaches an answer only to the run that sent it", () => {
    const sending = apply(signedIn(), { type: "run", policy: DEFAULT_POLICY });
    expect(apply(sending, { type: "remote", runId: 99, outcome: { kind: "completed", response, clientMs: 900 } })).toBe(sending);
    const done = apply(sending, { type: "remote", runId: 1, outcome: { kind: "completed", response, clientMs: 900 } });
    expect(done.lastRun?.outcome).toEqual({ kind: "completed", response, clientMs: 900 });
    // A late duplicate for a run that already finished is ignored.
    expect(apply(done, { type: "remote", runId: 1, outcome: { kind: "cancelled" } })).toBe(done);
    // After a reset, run ids keep counting, so an answer from before the reset can never match.
    const reset = apply(sending, { type: "reset" });
    expect(reset.nextRunId).toBe(2);
  });

  it("keeps the exact submitted request when the draft is edited during generation", () => {
    const sending = apply(signedIn(), { type: "run", policy: DEFAULT_POLICY });
    const submitted = sending.lastRun?.requestJson;
    const edited = apply(sending, { type: "edit", id: "m1", content: "A different question" }, { type: "remote", runId: 1, outcome: { kind: "completed", response, clientMs: 900 } });
    expect(edited.lastRun?.requestJson).toBe(submitted);
    const view = deriveStudioView(edited, DEFAULT_POLICY);
    expect(view).toMatchObject({ status: "completed", stale: true, submittedJson: submitted });
    expect(view.requestJson).not.toBe(submitted);
  });

  it("records every server outcome with a precise announcement", () => {
    const sending = apply(signedIn(), { type: "run", policy: DEFAULT_POLICY });
    const cases: [Parameters<typeof studioReducer>[1], string][] = [
      [{ type: "remote", runId: 1, outcome: { kind: "rate-limited", message: "Slow down.", retryAfterSeconds: 6, source: "application" } }, "Rate limited. Try again in 6 seconds."],
      [{ type: "remote", runId: 1, outcome: { kind: "rate-limited", message: "Busy.", retryAfterSeconds: null, source: "provider" } }, "Rate limited by the model provider. Try again shortly."],
      [{ type: "remote", runId: 1, outcome: { kind: "timed-out", message: "The model did not answer in time." } }, "Timed out. The model did not answer in time."],
      [{ type: "remote", runId: 1, outcome: { kind: "provider-unavailable", message: "The model service is overloaded.", retryable: true } }, "Provider unavailable. The model service is overloaded."],
      [{ type: "remote", runId: 1, outcome: { kind: "cancelled" } }, "The request was cancelled."],
      [{ type: "remote", runId: 1, outcome: { kind: "completed", response, clientMs: 900 } }, "The response arrived."],
    ];
    for (const [action, announcement] of cases) expect(apply(sending, action).announcement).toBe(announcement);
  });

  it("drops the signed-in state when the server says access is required", () => {
    const sending = apply(signedIn(), { type: "run", policy: DEFAULT_POLICY });
    const expired = apply(sending, { type: "remote", runId: 1, outcome: { kind: "access-required", message: "Sign in." } });
    expect(expired.execution).toEqual(available(false));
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

  it("says before any run whether a run can execute, needs a sign-in, or cannot execute here", () => {
    expect(deriveStudioView(start(), DEFAULT_POLICY).status).toBe("execution-unavailable");
    expect(deriveStudioView(apply(start(), { type: "execution", status: available(false) }), DEFAULT_POLICY).status).toBe("access-required");
    expect(deriveStudioView(apply(start(), { type: "execution", status: available(true) }), DEFAULT_POLICY)).toMatchObject({ status: "ready", submittedJson: null });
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

describe("Prompt Studio and the server's published limits", () => {
  const response = { model: "claude-haiku-5-5", text: "SELECT 1;", stopReason: "end" as const, usage: { inputTokens: 31, outputTokens: 18, cacheReadInputTokens: null, cacheWriteInputTokens: null }, timing: { totalMs: 840, timeToFirstTokenMs: null }, providerRequestId: "req_1" };

  it("uses the server's limits as its policy once published, and the default policy until then", () => {
    expect(studioPolicy(start().execution)).toBe(DEFAULT_POLICY);
    expect(studioPolicy(available(false, M4B_LIMITS))).toEqual({ ...DEFAULT_POLICY, allowedModels: ["claude-haiku-5-5"], allowedEffort: ["low"], maxOutputTokens: 512 });
  });

  it("fits the draft to stricter limits and says what changed, without touching the messages", () => {
    const draft = apply(start(), { type: "model", model: "claude-sonnet-5-6" }, { type: "effort", effort: "high" }, { type: "maxOutputTokens", value: "2048" }, { type: "edit", id: "m1", content: "My own question" });
    const s = apply(draft, { type: "execution", status: available(false, M4B_LIMITS) });
    expect(s).toMatchObject({ model: "claude-haiku-5-5", effort: "low", maxOutputTokens: "512", messages: draft.messages, system: draft.system });
    expect(s.settingsNotice).toBe("Adjusted to this server's limits: model Claude Haiku 5.5, effort low, maximum output 512 tokens.");
    expect(s.announcement).toBe(s.settingsNotice);
    const view = deriveStudioView(s, studioPolicy(s.execution));
    expect(view).toMatchObject({ limitsSource: "server", effortOptions: ["low"], offerModelDefault: false, effectiveEffort: "low", maxOutputCap: 512, settingsNotice: s.settingsNotice });
    expect(planRun(apply(s, { type: "execution", status: available(true, M4B_LIMITS) }), studioPolicy(s.execution))).toMatchObject({ kind: "send", body: { model: "claude-haiku-5-5", settings: { maxOutputTokens: 512, effort: "low" } } });
  });

  it("changes nothing when the draft already fits, or when the same limits arrive again", () => {
    expect(apply(start(), { type: "execution", status: available(true) })).toMatchObject({ model: "claude-haiku-5-5", effort: null, maxOutputTokens: "1024", settingsNotice: null, announcement: "Signed in." });
    const fitted = apply(start(), { type: "execution", status: available(false, M4B_LIMITS) });
    const edited = apply(fitted, { type: "maxOutputTokens", value: "300" });
    expect(edited.settingsNotice).toBeNull();
    const again = apply(edited, { type: "execution", status: available(true, M4B_LIMITS) });
    expect(again).toMatchObject({ maxOutputTokens: "300", effort: "low", settingsNotice: null, announcement: "Signed in." });
  });

  it("leaves typed text that is not a number for validation to report", () => {
    const { state, changes } = fitDraftToLimits(apply(start(), { type: "maxOutputTokens", value: "lots" }), M4B_LIMITS);
    expect(state.maxOutputTokens).toBe("lots");
    expect(changes).toEqual(["effort low"]);
  });

  it("never modifies a run in flight or its submitted request when the limits change", () => {
    const sending = apply(start(), { type: "execution", status: available(true) }, { type: "effort", effort: "medium" }, { type: "run", policy: DEFAULT_POLICY });
    const submitted = sending.lastRun?.requestJson;
    expect(submitted).toContain('"effort": "medium"');
    const narrowed = apply(sending, { type: "execution", status: available(true, M4B_LIMITS) });
    expect(narrowed.lastRun).toEqual(sending.lastRun);
    expect(narrowed.effort).toBe("low");
    // The answer still belongs to the run that was sent, and the view shows the draft has moved on.
    const done = apply(narrowed, { type: "remote", runId: 1, outcome: { kind: "completed", response, clientMs: 900 } });
    expect(done.lastRun?.requestJson).toBe(submitted);
    expect(deriveStudioView(done, studioPolicy(done.execution))).toMatchObject({ status: "completed", stale: true, submittedJson: submitted });
  });

  it("keeps the draft as it is when execution becomes unavailable", () => {
    const fitted = apply(start(), { type: "execution", status: available(true, M4B_LIMITS) });
    const off = apply(fitted, { type: "execution", status: { executionAvailable: false, signedIn: false, limits: null } });
    expect(off).toMatchObject({ model: fitted.model, effort: fitted.effort, maxOutputTokens: fitted.maxOutputTokens, settingsNotice: fitted.settingsNotice });
    expect(deriveStudioView(off, studioPolicy(off.execution)).limitsSource).toBe("studio-default");
  });

  it("chooses the lowest allowed effort when a model's default is not allowed", () => {
    const narrowed = apply(start(), { type: "execution", status: available(true, { ...DEFAULT_LIMITS, allowedEffort: ["low", "high"] }) });
    expect(narrowed.effort).toBe("low");
    expect(apply(narrowed, { type: "effort", effort: "high" }, { type: "model", model: "claude-sonnet-5-6" }).effort).toBe("high");
    expect(apply(narrowed, { type: "effort", effort: null }, { type: "model", model: "claude-sonnet-5-6" }).effort).toBe("low");
  });

  it("restores the example fitted to the server's limits", () => {
    const s = apply(start(), { type: "execution", status: available(true, M4B_LIMITS) }, { type: "edit", id: "m1", content: "x" }, { type: "reset" });
    expect(s).toMatchObject({ model: "claude-haiku-5-5", effort: "low", maxOutputTokens: "512", messages: [{ id: "m1", role: "user", content: STUDIO_EXAMPLE.user }] });
    expect(s.announcement).toBe("Example request restored. Adjusted to this server's limits: effort low, maximum output 512 tokens.");
  });
});
