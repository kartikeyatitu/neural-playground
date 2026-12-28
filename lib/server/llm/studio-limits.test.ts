import { createHash, randomBytes } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_POLICY } from "../../llm/policy";
import { initialStudioState, planRun, studioPolicy, studioReducer, type StudioAction, type StudioState } from "../../studio/studio-state";
import { fetchExecutionStatus, sendGenerate, type Fetch } from "../../studio/transport";
import { createSessionHandlers } from "../auth/handlers";
import { parseServerConfig, type Env } from "../config/env";
import { createLimiterStore } from "../limiter-store";
import { createGenerateHandler, type ExecutionDeps } from "./execution";
import { createTestProvider } from "./test-provider";

/**
 * End to end without a network or a real provider: the Studio's own transport, reducer and run plan
 * talk to the real session and generate handlers (wired as in production, with the test provider),
 * under the proposed M4B configuration. Shows that the Studio offers exactly what the server allows,
 * and that the server still refuses anything else on its own.
 */
const ORIGIN = "https://playground.example";
const CODE = "owner-access-code-0123456789";
const M4B: Env = {
  LLM_ENABLED: "true",
  LLM_SESSION_KEYS: `k1:${randomBytes(32).toString("base64url")}`,
  LLM_ACCESS_CODES: `owner:${createHash("sha256").update(CODE).digest("hex")}`,
  LLM_ALLOWED_MODELS: "claude-haiku-5-5",
  LLM_ALLOWED_EFFORT: "low",
  LLM_MAX_OUTPUT_TOKENS: "512",
  LLM_REQUESTS_PER_MINUTE: "5",
  LLM_BURST: "2",
};

function server(env: Env = M4B) {
  const provider = createTestProvider({ kind: "success" });
  const deps: ExecutionDeps = { config: () => parseServerConfig(env), provider: () => provider, store: createLimiterStore(), now: () => Date.now(), monotonic: () => Date.now(), requestId: () => "req", log: () => undefined };
  const session = createSessionHandlers(deps);
  const generate = createGenerateHandler(deps);
  let cookie = "";
  /** A same-origin browser: relative URLs, the session cookie attached by "the browser". */
  const browser: Fetch = async (input, init) => {
    const request = new Request(`${ORIGIN}${input}`, { ...init, headers: { ...Object.fromEntries(new Headers(init?.headers).entries()), origin: ORIGIN, "sec-fetch-site": "same-origin", "x-forwarded-for": "203.0.113.7", ...(cookie ? { cookie } : {}) } });
    const response = input === "/api/llm/generate" ? await generate(request) : request.method === "POST" ? await session.POST(request) : await session.GET(request);
    const set = response.headers.get("set-cookie");
    if (set) cookie = set.split(";")[0] ?? "";
    return response;
  };
  const signIn = () => browser("/api/llm/session", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ code: CODE }) });
  return { provider, browser, signIn };
}
const apply = (state: StudioState, ...actions: StudioAction[]) => actions.reduce(studioReducer, state);

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(Date.UTC(2026, 11, 28));
});
afterEach(() => vi.useRealTimers());

describe("Prompt Studio and the server's published limits (M4B configuration)", () => {
  it("publishes only what a request may ask for, and the Studio fits its draft to it visibly", async () => {
    const { browser } = server();
    const status = await fetchExecutionStatus(browser);
    expect(status).toEqual({
      executionAvailable: true,
      signedIn: false,
      limits: { allowedModels: ["claude-haiku-5-5"], defaultModel: "claude-haiku-5-5", allowedEffort: ["low"], maxOutputTokens: 512, maxMessages: 20, maxInputCharacters: 20_000, maxMessageCharacters: 10_000, streaming: false },
    });
    const state = apply(initialStudioState(DEFAULT_POLICY.defaultModel), { type: "execution", status });
    expect(state).toMatchObject({ model: "claude-haiku-5-5", effort: "low", maxOutputTokens: "512", settingsNotice: "Adjusted to this server's limits: effort low, maximum output 512 tokens." });
    expect(studioPolicy(state.execution)).toMatchObject({ allowedModels: ["claude-haiku-5-5"], allowedEffort: ["low"], maxOutputTokens: 512 });
  });

  it("runs the fitted draft through the full pipeline: one provider call with exactly the published settings", async () => {
    const { browser, signIn, provider } = server();
    expect((await signIn()).status).toBe(200);
    const state = apply(initialStudioState(DEFAULT_POLICY.defaultModel), { type: "execution", status: await fetchExecutionStatus(browser) });
    const plan = planRun(state, studioPolicy(state.execution));
    if (plan.kind !== "send") throw new Error(`expected a request to send, got ${JSON.stringify(plan)}`);
    expect(plan.body).toMatchObject({ model: "claude-haiku-5-5", settings: { maxOutputTokens: 512, effort: "low" }, stream: false });
    const outcome = await sendGenerate(plan.body, browser, new AbortController().signal, () => 0);
    expect(outcome.kind).toBe("completed");
    expect(provider.calls).toHaveLength(1);
    expect(provider.calls[0]).toMatchObject({ model: { id: "claude-haiku-5-5" }, effort: "low", request: { settings: { maxOutputTokens: 512 } } });
  });

  it("stays the authority: requests the Studio would no longer build are refused without calling the provider", async () => {
    const messages = [{ role: "user", content: "Schema: employees(id, name, department, salary)." }];
    for (const [request, path] of [
      [{ model: "claude-sonnet-5-6", messages, settings: { maxOutputTokens: 256, effort: "low" }, stream: false }, "model"],
      [{ model: "claude-haiku-5-5", messages, settings: { maxOutputTokens: 1024, effort: "low" }, stream: false }, "settings.maxOutputTokens"],
      // Effort omitted: Haiku 5.5's default (medium) would run, which this server does not allow.
      [{ model: "claude-haiku-5-5", messages, settings: { maxOutputTokens: 256 }, stream: false }, "settings.effort"],
      [{ model: "claude-haiku-5-5", messages, settings: { maxOutputTokens: 256, effort: "high" }, stream: false }, "settings.effort"],
    ] as const) {
      // A fresh server per case: the rate limit (burst 2) is checked before validation, by design.
      const { browser, signIn, provider } = server();
      await signIn();
      const outcome = await sendGenerate({ ...request }, browser, new AbortController().signal, () => 0);
      expect(outcome.kind, path).toBe("rejected");
      if (outcome.kind === "rejected") expect(outcome.fields.map((f) => f.path), path).toContain(path);
      expect(provider.calls, path).toHaveLength(0);
    }
  });

  it("publishes nothing while execution is off, and the Studio keeps its draft and default policy", async () => {
    const { browser } = server({ ...M4B, LLM_ENABLED: "false" });
    const status = await fetchExecutionStatus(browser);
    expect(status).toEqual({ executionAvailable: false, signedIn: false, limits: null });
    const before = initialStudioState(DEFAULT_POLICY.defaultModel);
    const after = apply(before, { type: "execution", status });
    expect({ ...after, announcement: "" }).toEqual({ ...before, execution: status, announcement: "" });
    expect(studioPolicy(after.execution)).toBe(DEFAULT_POLICY);
  });
});
