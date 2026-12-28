import "server-only";

/**
 * /api/llm/session: GET reports whether execution is available and whether this browser is signed
 * in; POST exchanges an access code for a signed session cookie; DELETE signs out.
 */
import { clientKey, isJsonContentType, isSameOrigin, isSecureRequest, parseJson, readBoundedText } from "../http/request";
import { executionLimits, type ExecutionLimits } from "../../llm/policy";
import { errorResponse, jsonResponse, llmError } from "../http/response";
import type { ExecutionDeps } from "../llm/execution";
import { clearSessionCookieHeader, createSessionToken, matchAccessCode, readSessionCookie, sessionCookieHeader, verifySessionToken } from "./session";

// #region session-handlers
/** A sign-in body is tiny; anything larger is refused before parsing. */
const SIGN_IN_MAX_BYTES = 1_024;

export interface SessionStatus {
  /** True only when execution is enabled, fully configured and a provider exists. */
  readonly executionAvailable: boolean;
  readonly signedIn: boolean;
  /**
   * What a request may ask for on this deployment (models, effort levels, output and input sizes), so
   * the Studio offers only settings the server accepts. Null when execution is unavailable: a disabled
   * deployment reveals nothing about its configuration. Not secret, and not authoritative: every
   * request is still checked against the full policy.
   */
  readonly limits: ExecutionLimits | null;
}

export function createSessionHandlers(deps: ExecutionDeps) {
  const log = (requestId: string, status: number, outcome: string, codeId?: string) => deps.log({ requestId, route: "session", status, outcome, ...(codeId ? { codeId } : {}), durationMs: 0 });

  async function GET(request: Request): Promise<Response> {
    const requestId = deps.requestId();
    const loaded = deps.config();
    const available = loaded.enabled && deps.provider(loaded.config) !== null;
    const signedIn = loaded.enabled && verifySessionToken(readSessionCookie(request.headers.get("cookie")), loaded.config, Math.floor(deps.now() / 1_000)).ok;
    const status: SessionStatus = { executionAvailable: available, signedIn: available && signedIn, limits: available && loaded.enabled ? executionLimits(loaded.config.policy) : null };
    return jsonResponse(status, 200, requestId);
  }

  async function POST(request: Request): Promise<Response> {
    const requestId = deps.requestId();
    const loaded = deps.config();
    if (!loaded.enabled || deps.provider(loaded.config) === null) {
      log(requestId, 503, "disabled");
      return errorResponse(llmError("disabled", "Model execution is not available."), requestId);
    }
    const { config } = loaded;
    if (!isSameOrigin(request, config.allowedOrigins)) return errorResponse(llmError("forbidden", "Cross-site requests are not allowed."), requestId);
    if (!isJsonContentType(request)) return errorResponse(llmError("unsupported-media-type", "Send the request as application/json."), requestId);

    // Every attempt counts, before the code is checked, so guessing is limited per client address.
    const now = deps.now();
    const rate = { capacity: config.accessAttemptsPerMinute, refillPerMinute: config.accessAttemptsPerMinute, maxKeys: config.policy.maxTrackedKeys, maxKeyLength: 64 };
    const attempt = deps.store.take("access", clientKey(request), now, rate);
    if (!attempt.allowed) {
      log(requestId, 429, "access-rate-limited");
      return errorResponse(llmError("rate-limited", "Too many sign-in attempts. Try again shortly.", attempt.retryAfterMs === null ? {} : { retryAfterMs: attempt.retryAfterMs }), requestId);
    }

    const body = await readBoundedText(request, SIGN_IN_MAX_BYTES);
    if (!body.ok) return errorResponse(llmError(body.code, body.message), requestId);
    const json = parseJson(body.text);
    const value = json.ok ? json.value : null;
    const code = typeof value === "object" && value !== null && !Array.isArray(value) && Object.keys(value).length === 1 && "code" in value && typeof value.code === "string" ? value.code : null;
    if (code === null) return errorResponse(llmError("invalid-request", 'Send {"code": "<access code>"}.'), requestId);

    // The same answer for every failure: unknown, expired and revoked codes are indistinguishable.
    const codeId = matchAccessCode(code, config, Math.floor(now / 1_000));
    if (codeId === null) {
      log(requestId, 401, "access-denied");
      return errorResponse(llmError("unauthenticated", "That access code is not valid."), requestId);
    }
    const token = createSessionToken(codeId, Math.floor(now / 1_000), config);
    log(requestId, 200, "signed-in", codeId);
    return jsonResponse({ signedIn: true, expiresInSeconds: config.sessionTtlSeconds }, 200, requestId, { "Set-Cookie": sessionCookieHeader(token, config.sessionTtlSeconds, isSecureRequest(request)) });
  }

  async function DELETE(request: Request): Promise<Response> {
    const requestId = deps.requestId();
    const loaded = deps.config();
    const allowed = loaded.enabled ? loaded.config.allowedOrigins : [];
    if (!isSameOrigin(request, allowed)) return errorResponse(llmError("forbidden", "Cross-site requests are not allowed."), requestId);
    return jsonResponse({ signedIn: false }, 200, requestId, { "Set-Cookie": clearSessionCookieHeader(isSecureRequest(request)) });
  }

  return { GET, POST, DELETE };
}
// #endregion
