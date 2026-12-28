import { describe, expect, it } from "vitest";
import { fetchExecutionStatus, parseExecutionLimits, sendGenerate, signIn, type Fetch } from "./transport";

const json = (body: unknown, status = 200, headers: Record<string, string> = {}) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", ...headers } });
const fixed = (response: Response | Error): Fetch => async () => {
  if (response instanceof Error) throw response;
  return response;
};
const signal = new AbortController().signal;
const now = (() => {
  let t = 0;
  return () => (t += 50);
})();
const error = (code: string, message: string, extra: Record<string, unknown> = {}) => ({ error: { code, message, retryable: false, requestId: "r", ...extra } });

// #region tests-transport
const LIMITS = { allowedModels: ["claude-haiku-5-5"], defaultModel: "claude-haiku-5-5", allowedEffort: ["low"], maxOutputTokens: 512, maxMessages: 20, maxInputCharacters: 20_000, maxMessageCharacters: 10_000, streaming: false };
const OFF = { executionAvailable: false, signedIn: false, limits: null };

describe("execution status", () => {
  it("reads the server's status and limits, and treats any failure as unavailable", async () => {
    expect(await fetchExecutionStatus(fixed(json({ executionAvailable: true, signedIn: false, limits: LIMITS })))).toEqual({ executionAvailable: true, signedIn: false, limits: LIMITS });
    for (const f of [fixed(json({ executionAvailable: "yes" })), fixed(json({}, 500)), fixed(new TypeError("offline"))]) expect(await fetchExecutionStatus(f)).toEqual(OFF);
  });

  it("treats an available status without valid limits as unavailable, never guessing them", async () => {
    for (const limits of [undefined, null, {}, { ...LIMITS, allowedModels: [] }]) expect(await fetchExecutionStatus(fixed(json({ executionAvailable: true, signedIn: true, limits })))).toEqual(OFF);
  });

  it("ignores limits on an unavailable status", async () => {
    expect(await fetchExecutionStatus(fixed(json({ executionAvailable: false, signedIn: false, limits: LIMITS })))).toEqual(OFF);
  });
});

describe("published limits", () => {
  it("accepts limits that form a valid policy, keeping only the known fields", () => {
    expect(parseExecutionLimits({ ...LIMITS, apiKey: "sk-should-not-survive", requestsPerMinute: 5 })).toEqual(LIMITS);
  });

  it("rejects unknown models and levels, sizes that are not positive whole numbers, and inconsistent limits", () => {
    const bad: Record<string, unknown>[] = [
      { allowedModels: ["gpt-unknown"] },
      { allowedModels: "claude-haiku-5-5" },
      { defaultModel: "claude-sonnet-5-6" },
      { allowedEffort: ["turbo"] },
      { allowedEffort: [] },
      { maxOutputTokens: 0 },
      { maxOutputTokens: 512.5 },
      { maxOutputTokens: "512" },
      { maxOutputTokens: 1_000_000 },
      { maxMessageCharacters: 30_000 },
    ];
    for (const change of bad) expect(parseExecutionLimits({ ...LIMITS, ...change }), JSON.stringify(change)).toBeNull();
    for (const value of [null, [], "limits", 42]) expect(parseExecutionLimits(value)).toBeNull();
  });
});

describe("sign-in", () => {
  it("reports success or the server's message", async () => {
    expect(await signIn("code", fixed(json({ signedIn: true })))).toEqual({ ok: true });
    expect(await signIn("code", fixed(json(error("unauthenticated", "That access code is not valid."), 401)))).toEqual({ ok: false, message: "That access code is not valid." });
    expect(await signIn("code", fixed(new TypeError("offline")))).toEqual({ ok: false, message: "The server could not be reached." });
  });
});

describe("generate", () => {
  const response = { model: "m", text: "t", stopReason: "end", usage: { inputTokens: 3, outputTokens: null, cacheReadInputTokens: null, cacheWriteInputTokens: null }, timing: { totalMs: 40, timeToFirstTextMs: null }, providerRequestId: null };

  it("maps a well-formed 200 to a completed outcome with the browser-measured time", async () => {
    expect(await sendGenerate({}, fixed(json({ response })), signal, now)).toEqual({ kind: "completed", response, clientMs: 50 });
  });

  it("treats a malformed 200 as unavailable, never as a response", async () => {
    expect((await sendGenerate({}, fixed(json({ response: { text: 1 } })), signal, now)).kind).toBe("unavailable");
  });

  it("maps every error status to a Studio state", async () => {
    const cases: [Response, string][] = [
      [json(error("unauthenticated", "Sign in."), 401), "access-required"],
      [json(error("rate-limited", "Slow down."), 429, { "retry-after": "6" }), "rate-limited"],
      [json(error("busy", "Busy."), 429), "rate-limited"],
      [json(error("invalid-request", "Bad.", { fields: [{ path: "model", message: "is not a known model." }] }), 400), "rejected"],
      [json(error("forbidden", "Cross-site."), 403), "rejected"],
      [json(error("payload-too-large", "Too big."), 413), "rejected"],
      [json(error("disabled", "Not available."), 503), "unavailable"],
      [json(error("busy", "Busy."), 503), "rate-limited"],
      [json(error("provider-rate-limited", "Provider busy."), 503, { "retry-after": "7" }), "rate-limited"],
      [json(error("provider-unavailable", "Down."), 502), "provider-unavailable"],
      [json(error("provider-rejected", "Refused."), 502), "provider-unavailable"],
      [json(error("invalid-provider-response", "Odd."), 502), "provider-unavailable"],
      [json(error("timeout", "Too slow."), 504), "timed-out"],
      [json(error("timeout", "Upload too slow."), 408), "timed-out"],
      [json(error("cancelled", "Cancelled."), 499), "cancelled"],
      [json(error("internal", "Oops."), 500), "unavailable"],
      [new Response("<html>gateway</html>", { status: 502 }), "unavailable"],
    ];
    for (const [r, kind] of cases) expect((await sendGenerate({}, fixed(r), signal, now)).kind, `${r.status}`).toBe(kind);
    expect(await sendGenerate({}, fixed(json(error("rate-limited", "Slow down."), 429, { "retry-after": "6" })), signal, now)).toMatchObject({ retryAfterSeconds: 6, source: "application" });
    // Provider throttling is told apart from the application's own limits.
    expect(await sendGenerate({}, fixed(json(error("provider-rate-limited", "Provider busy."), 503, { "retry-after": "7" })), signal, now)).toMatchObject({ retryAfterSeconds: 7, source: "provider" });
    expect(await sendGenerate({}, fixed(json(error("provider-unavailable", "Not here.", { retryable: false }), 502)), signal, now)).toMatchObject({ kind: "provider-unavailable", retryable: false });
    expect(await sendGenerate({}, fixed(json(error("invalid-request", "Bad.", { fields: [{ path: "model", message: "x" }, "junk"] }), 400)), signal, now)).toMatchObject({ fields: [{ path: "model", message: "x" }] });
  });

  it("reports cancellation when the browser aborts while the body is downloading (PR #17 review)", async () => {
    const controller = new AbortController();
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(new TextEncoder().encode('{"response":'));
        controller.abort();
        c.error(new DOMException("The operation was aborted.", "AbortError"));
      },
    });
    const outcome = await sendGenerate({}, fixed(new Response(body, { status: 200, headers: { "content-type": "application/json" } })), controller.signal, now);
    expect(outcome).toEqual({ kind: "cancelled" });
  });

  it("reports cancellation when the browser aborts, and an unreachable server otherwise", async () => {
    const controller = new AbortController();
    controller.abort();
    expect(await sendGenerate({}, fixed(new DOMException("aborted", "AbortError")), controller.signal, now)).toEqual({ kind: "cancelled" });
    expect(await sendGenerate({}, fixed(new TypeError("offline")), signal, now)).toMatchObject({ kind: "unavailable" });
  });
});
// #endregion
