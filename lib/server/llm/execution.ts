import "server-only";

/**
 * The model execution pipeline behind POST /api/llm/generate. The route file only wires production
 * dependencies; everything here takes its dependencies as parameters, so the whole pipeline is tested
 * with real Request objects, a fake clock and the injected test provider.
 *
 * Guard order (each failure returns before any later step runs):
 *  1. method          cheap, no state
 *  2. kill switch     a disabled or misconfigured deployment answers 503 and reveals nothing else
 *  3. origin          cross-site requests are refused before any cookie is examined
 *  4. content type    only application/json, which a cross-site HTML form cannot send
 *  5. session         signature, expiry and revocation, on every request
 *  6. rate limits     per access code, then per instance, before the body is read, so a flood
 *                     cannot make the server buffer and parse bodies
 *  7. body            at most maxBodyBytes, counted from the stream, within the upload deadline
 *  8. JSON + shape    parseLlmRequest: capability-aware runtime validation
 *  9. policy          checkPolicy: allowlist, sizes, output tokens, effective effort, streaming
 * 10. lease           concurrency per access code and per instance, held until the provider's work
 *                     has really finished (not just until the response is sent)
 * 11. service         deadline, cancellation, output validation
 *
 * One request deadline (policy.requestTimeoutMs) starts when the request arrives. The upload, the
 * validation and the provider call all spend from it: the provider gets only what is left.
 */
import type { LlmError } from "../../llm/contract";
import { findModel } from "../../llm/models";
import { checkPolicy, limiterConfigs } from "../../llm/policy";
import { parseLlmRequest } from "../../llm/validate";
import { readSessionCookie, verifySessionToken } from "../auth/session";
import type { ConfigResult, ServerConfig } from "../config/env";
import { isJsonContentType, isSameOrigin, parseJson, readBoundedText } from "../http/request";
import { errorResponse, jsonResponse, llmError } from "../http/response";
import { sseResponse, type StreamSource } from "../http/sse";
import type { LimiterStore } from "../limiter-store";
import type { LlmProvider } from "./provider";
import { executeGeneration, executeStream, type StreamExecution } from "./service";

/** The least time worth starting a provider call with; less than this is refused as a timeout. */
export const MIN_PROVIDER_BUDGET_MS = 1_000;

// #region execution-deps
export interface ExecutionLog {
  readonly requestId: string;
  readonly route: "generate" | "session";
  readonly status: number;
  readonly outcome: string;
  /** The access-code id, never the code or the session token. */
  readonly codeId?: string;
  readonly model?: string;
  readonly durationMs: number;
  /** The provider adapter that handled the call, e.g. "anthropic". */
  readonly provider?: string;
  /** The provider's id for the call, to find it in the provider console. Never a secret. */
  readonly providerRequestId?: string;
  /** Token counts exactly as the provider reported them (absent when not reported). */
  readonly inputTokens?: number;
  readonly outputTokens?: number;
  readonly cacheReadInputTokens?: number;
  readonly cacheWriteInputTokens?: number;
  /** Streaming requests only. */
  readonly stream?: true;
  /** Streaming only: server time from the provider call to the first text delta, when there was one. */
  readonly timeToFirstTextMs?: number;
}

export interface ExecutionDeps {
  readonly config: () => ConfigResult;
  /**
   * The provider for this configuration, or null when none is selected (execution unavailable).
   * Resolved per request, so the SDK client is only created once a request needs it.
   */
  readonly provider: (config: ServerConfig) => LlmProvider | null;
  readonly store: LimiterStore;
  /** Wall-clock milliseconds (sessions, limiters, leases). */
  readonly now: () => number;
  /** Monotonic milliseconds (durations). */
  readonly monotonic: () => number;
  readonly requestId: () => string;
  /** Metadata only: never prompts, responses, codes or tokens. */
  readonly log: (entry: ExecutionLog) => void;
}
// #endregion

// #region generate-handler
export function createGenerateHandler(deps: ExecutionDeps): (request: Request) => Promise<Response> {
  return async (request) => {
    const requestId = deps.requestId();
    const started = deps.monotonic();
    let codeId: string | undefined;
    let model: string | undefined;
    let providerId: string | undefined;
    let usage: Partial<Pick<ExecutionLog, "providerRequestId" | "inputTokens" | "outputTokens" | "cacheReadInputTokens" | "cacheWriteInputTokens">> = {};
    const reply = (response: Response, outcome: string) => {
      deps.log({ requestId, route: "generate", status: response.status, outcome, ...(codeId ? { codeId } : {}), ...(model ? { model } : {}), durationMs: Math.round(deps.monotonic() - started), ...(providerId ? { provider: providerId } : {}), ...usage });
      return response;
    };
    const fail = (error: LlmError, outcome: string, options: { status?: number; headers?: Readonly<Record<string, string>> } = {}) => reply(errorResponse(error, requestId, options), outcome);

    /**
     * The SSE stream for an opened execution: `start`, the deltas, then exactly one terminal event.
     * The log line is written once, when the stream ends: at its terminal event, or when the client
     * disconnects first.
     */
    const streamReply = (streaming: StreamExecution, modelId: string): Response => {
      let logged = false;
      const logEnd = (outcome: string) => {
        if (logged) return;
        logged = true;
        const first = streaming.timing().firstTextMs;
        deps.log({ requestId, route: "generate", status: 200, outcome, ...(codeId ? { codeId } : {}), ...(model ? { model } : {}), durationMs: Math.round(deps.monotonic() - started), ...(providerId ? { provider: providerId } : {}), ...usage, stream: true, ...(first === null ? {} : { timeToFirstTextMs: first }) });
      };
      let phase: "start" | "body" | "ended" = "start";
      const source: StreamSource = {
        async next() {
          if (phase === "start") {
            phase = "body";
            return { type: "start", model: modelId, requestId };
          }
          if (phase === "ended") return null;
          const step = await streaming.next();
          if (step === null) {
            phase = "ended";
            return null;
          }
          if (step.type === "delta") return { type: "delta", text: step.text };
          phase = "ended";
          if (step.type === "done") {
            const { usage: tokens, providerRequestId } = step.response;
            usage = {
              ...(providerRequestId === null ? {} : { providerRequestId }),
              ...(tokens.inputTokens === null ? {} : { inputTokens: tokens.inputTokens }),
              ...(tokens.outputTokens === null ? {} : { outputTokens: tokens.outputTokens }),
              ...(tokens.cacheReadInputTokens === null ? {} : { cacheReadInputTokens: tokens.cacheReadInputTokens }),
              ...(tokens.cacheWriteInputTokens === null ? {} : { cacheWriteInputTokens: tokens.cacheWriteInputTokens }),
            };
            logEnd("ok");
            return { type: "done", response: step.response };
          }
          if (step.failure.providerRequestId !== undefined) usage = { providerRequestId: step.failure.providerRequestId };
          logEnd(step.failure.diagnostic);
          return { type: "error", error: { ...step.failure.error, requestId } };
        },
        cancel() {
          streaming.cancel();
          if (phase !== "ended") logEnd("client-disconnected");
          phase = "ended";
        },
      };
      return sseResponse(source, requestId);
    };
    // One deadline for the whole request, counted from its arrival: upload, validation and the
    // provider call all spend from the same budget.
    const remaining = (config: ServerConfig) => started + config.policy.requestTimeoutMs - deps.monotonic();

    try {
      if (request.method !== "POST") return fail(llmError("invalid-request", "Use POST."), "method", { status: 405, headers: { Allow: "POST" } });

      const loaded = deps.config();
      const provider = loaded.enabled ? deps.provider(loaded.config) : null;
      if (!loaded.enabled || provider === null) return fail(llmError("disabled", "Model execution is not available."), loaded.enabled ? "no-provider" : loaded.reason);
      const { config } = loaded;
      providerId = provider.id;

      if (!isSameOrigin(request, config.allowedOrigins)) return fail(llmError("forbidden", "Cross-site requests are not allowed."), "origin");
      if (!isJsonContentType(request)) return fail(llmError("unsupported-media-type", "Send the request as application/json."), "content-type");

      const nowMs = deps.now();
      const session = verifySessionToken(readSessionCookie(request.headers.get("cookie")), config, Math.floor(nowMs / 1_000));
      if (!session.ok) return fail(llmError("unauthenticated", "Sign in with an access code to run prompts."), `session-${session.reason}`);
      codeId = session.session.codeId;

      const limits = limiterConfigs(config.policy);
      const perCode = deps.store.take("session", `code:${codeId}`, nowMs, limits.rate);
      if (!perCode.allowed) return fail(llmError("rate-limited", "Too many requests. Try again shortly.", perCode.retryAfterMs === null ? {} : { retryAfterMs: perCode.retryAfterMs }), `rate-${perCode.reason}`);
      const perInstance = deps.store.take("instance", "instance", nowMs, { ...limits.rate, capacity: config.instanceRequestsPerMinute, refillPerMinute: config.instanceRequestsPerMinute });
      if (!perInstance.allowed) return fail(llmError("rate-limited", "The server is handling too many requests. Try again shortly.", perInstance.retryAfterMs === null ? {} : { retryAfterMs: perInstance.retryAfterMs }), `instance-rate-${perInstance.reason}`);

      // The upload gets its own deadline, carved out of the request deadline (never added to it).
      const body = await readBoundedText(request, config.maxBodyBytes, { timeoutMs: Math.min(config.uploadTimeoutMs, remaining(config)), signal: request.signal });
      if (!body.ok) {
        if (body.code === "timeout") return fail(llmError("timeout", body.message), "body-timeout", { status: 408 });
        return fail(llmError(body.code, body.message), `body-${body.code}`);
      }
      const json = parseJson(body.text);
      if (!json.ok) return fail(llmError("invalid-request", "The request body is not valid JSON."), "json");
      const parsed = parseLlmRequest(json.value);
      if (!parsed.ok) return fail(llmError("invalid-request", "The request is not valid.", { fields: parsed.errors }), "validation");
      model = parsed.value.model;
      const decision = checkPolicy(parsed.value, config.policy);
      if (!decision.allowed) return fail(decision.disabled ? llmError("disabled", "Model execution is not available.") : llmError("invalid-request", "The request is outside the server limits.", { fields: decision.errors }), "policy");
      const capabilities = findModel(parsed.value.model);
      if (!capabilities) return fail(llmError("invalid-request", "The model is not available."), "model");

      // What the upload and validation used is gone: the provider only gets what is left, and a request
      // with too little left is refused before it can start a paid call it could not finish.
      if (remaining(config) < MIN_PROVIDER_BUDGET_MS) return fail(llmError("timeout", "The request ran out of time before the model was called."), "deadline-before-provider");

      // The current time, not the time before the body was read: a slow upload must not backdate the
      // lease, or it could expire while the provider is still running.
      const lease = deps.store.acquire(`code:${codeId}`, requestId, deps.now(), limits.concurrency);
      if (!lease.acquired) {
        return lease.reason === "instance-busy"
          ? fail(llmError("busy", "The server is busy. Try again shortly.", { retryAfterMs: 2_000 }), "instance-busy", { status: 503 })
          : fail(llmError("busy", "A request is already running for this access code."), lease.reason);
      }

      if (parsed.value.stream) {
        let streaming: StreamExecution;
        try {
          streaming = executeStream(parsed.value, capabilities, request.signal, { provider, timeoutMs: remaining(config), idleTimeoutMs: config.policy.streamIdleTimeoutMs, now: deps.monotonic });
        } catch (error) {
          deps.store.release(requestId);
          throw error;
        }
        // As for non-streaming calls, capacity is released when the provider's work has really ended.
        void streaming.settled.finally(() => deps.store.release(requestId));
        const failure = await streaming.opened;
        if (failure !== null) {
          // Nothing has been sent yet: an ordinary HTTP error, exactly as without streaming.
          if (failure.providerRequestId !== undefined) usage = { providerRequestId: failure.providerRequestId };
          return fail(failure.error, failure.diagnostic);
        }
        return streamReply(streaming, capabilities.id);
      }

      let execution;
      try {
        execution = executeGeneration(parsed.value, capabilities, request.signal, { provider, timeoutMs: remaining(config), now: deps.monotonic });
      } catch (error) {
        deps.store.release(requestId);
        throw error;
      }
      // The lease is released when the provider's work has really ended, not when the response is sent:
      // after a timeout a provider that ignores cancellation still holds capacity, until its lease expires.
      void execution.settled.finally(() => deps.store.release(requestId));

      const result = await execution.result;
      if (!result.ok) {
        if (result.providerRequestId !== undefined) usage = { providerRequestId: result.providerRequestId };
        return fail(result.error, result.diagnostic);
      }
      const { usage: tokens, providerRequestId } = result.response;
      usage = {
        ...(providerRequestId === null ? {} : { providerRequestId }),
        ...(tokens.inputTokens === null ? {} : { inputTokens: tokens.inputTokens }),
        ...(tokens.outputTokens === null ? {} : { outputTokens: tokens.outputTokens }),
        ...(tokens.cacheReadInputTokens === null ? {} : { cacheReadInputTokens: tokens.cacheReadInputTokens }),
        ...(tokens.cacheWriteInputTokens === null ? {} : { cacheWriteInputTokens: tokens.cacheWriteInputTokens }),
      };
      return reply(jsonResponse({ response: result.response }, 200, requestId), "ok");
    } catch {
      return fail(llmError("internal", "Something went wrong. Try again later."), "internal");
    }
  };
}
// #endregion
