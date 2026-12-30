import "server-only";

/**
 * Server-only configuration for model execution, parsed from environment variables.
 *
 * - Disabled by default: execution is on only when LLM_ENABLED is exactly "true".
 * - Fails closed: if execution is requested but any security setting is missing or malformed, the
 *   result is "misconfigured" and execution stays off. Problems name variables, never their values.
 * - Read at request time (readServerConfig), never at import time, so static page builds do not
 *   depend on credentials being present.
 * - A provider runs only when LLM_PROVIDER names it explicitly and its credential is well formed;
 *   an API key on its own never enables anything. Preview deployments never execute.
 */
import { EFFORT_LEVELS, type EffortLevel } from "../../llm/contract";
import { DEFAULT_POLICY, validatePolicy, type RequestPolicy } from "../../llm/policy";

// #region server-config-types
export interface SessionKey {
  /** Short identifier written into each session, so keys can be rotated. */
  readonly id: string;
  readonly secret: Buffer;
}

export interface AccessCode {
  readonly id: string;
  /** SHA-256 of the code. The code itself is never stored. */
  readonly hash: Buffer;
  /** Unix seconds after which the code stops working, or null. */
  readonly expiresAt: number | null;
}

/** The model provider this deployment may call, with its server-only credential. */
export interface ProviderSettings {
  readonly id: "anthropic";
  /** Never logged, returned or shown; only the provider adapter's SDK client receives it. */
  readonly apiKey: string;
}

export interface ServerConfig {
  readonly policy: RequestPolicy;
  /** null: no provider selected, so execution is unavailable even when enabled. */
  readonly provider: ProviderSettings | null;
  /** The first key signs new sessions; every listed key can verify. Removing a key revokes its sessions. */
  readonly sessionKeys: readonly SessionKey[];
  readonly accessCodes: readonly AccessCode[];
  readonly revokedCodeIds: readonly string[];
  /** Sessions issued before this time (Unix seconds) are rejected. */
  readonly sessionsValidAfter: number;
  readonly sessionTtlSeconds: number;
  readonly maxBodyBytes: number;
  /** Extra allowed origins (e.g. a custom domain); the request's own origin is always allowed. */
  readonly allowedOrigins: readonly string[];
  /** Requests per minute for the whole server instance, across all sessions. */
  readonly instanceRequestsPerMinute: number;
  /** Sign-in attempts per minute per client address. */
  readonly accessAttemptsPerMinute: number;
  /**
   * Upload deadline: the most time the request body may take to arrive. It is part of the overall
   * request deadline (policy.requestTimeoutMs), never added to it.
   */
  readonly uploadTimeoutMs: number;
}

export type ConfigResult =
  | { readonly enabled: true; readonly config: ServerConfig }
  | { readonly enabled: false; readonly reason: "disabled" | "misconfigured"; readonly problems: readonly string[] };

export type Env = Readonly<Record<string, string | undefined>>;

/** Hard bounds for the server-only settings (the request policy has its own ceilings). */
export const CONFIG_BOUNDS = {
  sessionTtlSeconds: { min: 300, max: 43_200, fallback: 7_200 },
  maxBodyBytes: { min: 1_024, max: 262_144, fallback: 131_072 },
  instanceRequestsPerMinute: { min: 1, max: 600, fallback: 60 },
  accessAttemptsPerMinute: { min: 1, max: 60, fallback: 5 },
  uploadTimeoutMs: { min: 1_000, max: 30_000, fallback: 10_000 },
  streamIdleTimeoutMs: { min: 1_000, max: 55_000, fallback: 15_000 },
  minSecretBytes: 32,
} as const;

/**
 * The platform's limit for POST /api/llm/generate (`maxDuration` in its route file, which must be a
 * literal; a test keeps the two equal). The request deadline must end well before it, so the server
 * always answers with its own timeout instead of being cut off by the platform.
 */
export const GENERATE_MAX_DURATION_SECONDS = 60;
export const MAX_REQUEST_DEADLINE_MS = (GENERATE_MAX_DURATION_SECONDS - 5) * 1_000;
// #endregion

// #region parse-server-config
const ID = /^[a-z0-9][a-z0-9-]{0,31}$/;
const list = (raw: string | undefined) => (raw ?? "").split(",").map((s) => s.trim()).filter((s) => s !== "");

/** A whole number from an optional variable, within bounds; a problem when present but invalid. */
function integer(env: Env, name: string, bounds: { min: number; max: number; fallback: number }, problems: string[]): number {
  const raw = env[name];
  if (raw === undefined || raw.trim() === "") return bounds.fallback;
  const value = /^\d{1,9}$/.test(raw.trim()) ? Number(raw.trim()) : Number.NaN;
  if (!Number.isSafeInteger(value) || value < bounds.min || value > bounds.max) {
    problems.push(`${name} must be a whole number from ${bounds.min} to ${bounds.max}.`);
    return bounds.fallback;
  }
  return value;
}

function parseSessionKeys(raw: string | undefined, problems: string[]): SessionKey[] {
  const keys: SessionKey[] = [];
  for (const entry of list(raw)) {
    const [id = "", encoded = "", extra] = entry.split(":");
    const secret = /^[A-Za-z0-9_-]+$/.test(encoded) ? Buffer.from(encoded, "base64url") : Buffer.alloc(0);
    if (!ID.test(id) || extra !== undefined || secret.length < CONFIG_BOUNDS.minSecretBytes) {
      problems.push(`LLM_SESSION_KEYS has an entry that is not "id:base64url-secret" with at least ${CONFIG_BOUNDS.minSecretBytes} random bytes.`);
      continue;
    }
    if (keys.some((k) => k.id === id)) problems.push(`LLM_SESSION_KEYS repeats the key id "${id}".`);
    else keys.push({ id, secret });
  }
  if (keys.length === 0) problems.push("LLM_SESSION_KEYS must list at least one signing key.");
  return keys;
}

function parseAccessCodes(raw: string | undefined, problems: string[]): AccessCode[] {
  const codes: AccessCode[] = [];
  for (const entry of list(raw)) {
    const [id = "", hex = "", expires, extra] = entry.split(":");
    const expiresAt = expires === undefined ? null : /^\d{1,12}$/.test(expires) ? Number(expires) : Number.NaN;
    if (!ID.test(id) || !/^[0-9a-f]{64}$/.test(hex) || extra !== undefined || Number.isNaN(expiresAt)) {
      problems.push('LLM_ACCESS_CODES has an entry that is not "id:sha256-hex" or "id:sha256-hex:expiry-unix-seconds".');
      continue;
    }
    if (codes.some((c) => c.id === id)) problems.push(`LLM_ACCESS_CODES repeats the code id "${id}".`);
    else codes.push({ id, hash: Buffer.from(hex, "hex"), expiresAt });
  }
  if (codes.length === 0) problems.push("LLM_ACCESS_CODES must list at least one access code.");
  return codes;
}

/** Policy overrides on top of DEFAULT_POLICY; validatePolicy then enforces the ceilings. */
function parsePolicy(env: Env, problems: string[]): RequestPolicy {
  const models = list(env.LLM_ALLOWED_MODELS);
  const num = (name: string, fallback: number) => integer(env, name, { min: 0, max: 1_000_000, fallback }, problems);
  const allowedModels = models.length > 0 ? models : DEFAULT_POLICY.allowedModels;
  // LLM_ALLOWED_EFFORT narrows the effort levels (e.g. "low"); empty keeps the default list.
  const efforts = list(env.LLM_ALLOWED_EFFORT);
  const allowedEffort = efforts.filter((e): e is EffortLevel => EFFORT_LEVELS.some((l) => l === e));
  if (allowedEffort.length !== efforts.length) problems.push(`LLM_ALLOWED_EFFORT may only list ${EFFORT_LEVELS.join(", ")}.`);
  const policy: RequestPolicy = {
    ...DEFAULT_POLICY,
    enabled: true,
    allowedModels,
    allowedEffort: efforts.length > 0 ? allowedEffort : DEFAULT_POLICY.allowedEffort,
    defaultModel: allowedModels.includes(DEFAULT_POLICY.defaultModel) ? DEFAULT_POLICY.defaultModel : (allowedModels[0] ?? DEFAULT_POLICY.defaultModel),
    maxOutputTokens: num("LLM_MAX_OUTPUT_TOKENS", DEFAULT_POLICY.maxOutputTokens),
    requestTimeoutMs: num("LLM_REQUEST_TIMEOUT_MS", DEFAULT_POLICY.requestTimeoutMs),
    requestsPerMinute: num("LLM_REQUESTS_PER_MINUTE", DEFAULT_POLICY.requestsPerMinute),
    burst: num("LLM_BURST", DEFAULT_POLICY.burst),
    maxConcurrentPerSession: num("LLM_MAX_CONCURRENT_PER_SESSION", DEFAULT_POLICY.maxConcurrentPerSession),
    maxConcurrentPerInstance: num("LLM_MAX_CONCURRENT_PER_INSTANCE", DEFAULT_POLICY.maxConcurrentPerInstance),
    // Streaming (M5) is off unless LLM_STREAMING_ENABLED is exactly "true".
    streamingEnabled: env.LLM_STREAMING_ENABLED === "true",
    streamIdleTimeoutMs: integer(env, "LLM_STREAM_IDLE_TIMEOUT_MS", CONFIG_BOUNDS.streamIdleTimeoutMs, problems),
  };
  // The stream idle timeout can never outlast the request deadline.
  const withIdle: RequestPolicy = { ...policy, streamIdleTimeoutMs: Math.min(policy.streamIdleTimeoutMs, policy.requestTimeoutMs) };
  for (const problem of validatePolicy(withIdle)) problems.push(`Policy: ${problem}`);
  if (withIdle.requestTimeoutMs > MAX_REQUEST_DEADLINE_MS) problems.push(`LLM_REQUEST_TIMEOUT_MS can be at most ${MAX_REQUEST_DEADLINE_MS}, so the request deadline ends before the platform's ${GENERATE_MAX_DURATION_SECONDS} s limit.`);
  return withIdle;
}

/**
 * The selected provider. Empty LLM_PROVIDER: none (execution stays unavailable). "anthropic": needs
 * ANTHROPIC_API_KEY, checked for shape only (the provider decides whether it is valid).
 */
function parseProvider(env: Env, problems: string[]): ProviderSettings | null {
  const selected = (env.LLM_PROVIDER ?? "").trim();
  if (selected === "") return null;
  if (selected !== "anthropic") {
    problems.push('LLM_PROVIDER must be "anthropic" or empty.');
    return null;
  }
  const key = env.ANTHROPIC_API_KEY ?? "";
  if (!/^[\x21-\x7e]{20,512}$/.test(key)) {
    problems.push("ANTHROPIC_API_KEY is missing or malformed.");
    return null;
  }
  // The SDK adds these headers to every request, and they can replace the key (PR #19 review).
  if ((env.ANTHROPIC_CUSTOM_HEADERS ?? "").trim() !== "") {
    problems.push("ANTHROPIC_CUSTOM_HEADERS must not be set: the SDK would add its headers, credentials included, to every request.");
    return null;
  }
  return { id: "anthropic", apiKey: key };
}

/** Pure: the same environment always gives the same result. Secrets never appear in problems. */
export function parseServerConfig(env: Env): ConfigResult {
  // Vercel marks preview deployments; they never execute, whatever else is configured.
  if (env.VERCEL_ENV === "preview") return { enabled: false, reason: "disabled", problems: [] };
  if (env.LLM_ENABLED !== "true") return { enabled: false, reason: "disabled", problems: [] };
  const problems: string[] = [];
  const provider = parseProvider(env, problems);
  const policy = parsePolicy(env, problems);
  const sessionKeys = parseSessionKeys(env.LLM_SESSION_KEYS, problems);
  const accessCodes = parseAccessCodes(env.LLM_ACCESS_CODES, problems);
  const revokedCodeIds = list(env.LLM_REVOKED_CODE_IDS);
  if (revokedCodeIds.some((id) => !ID.test(id))) problems.push("LLM_REVOKED_CODE_IDS must list code ids.");
  const validAfterRaw = (env.LLM_SESSIONS_VALID_AFTER ?? "").trim();
  const sessionsValidAfter = validAfterRaw === "" ? 0 : /^\d{1,12}$/.test(validAfterRaw) ? Number(validAfterRaw) : Number.NaN;
  if (Number.isNaN(sessionsValidAfter)) problems.push("LLM_SESSIONS_VALID_AFTER must be Unix seconds.");
  const allowedOrigins = list(env.LLM_ALLOWED_ORIGINS);
  for (const origin of allowedOrigins) {
    let ok = false;
    try {
      const url = new URL(origin);
      ok = url.origin === origin && (url.protocol === "https:" || url.hostname === "localhost");
    } catch {
      ok = false;
    }
    if (!ok) problems.push("LLM_ALLOWED_ORIGINS must list origins such as https://example.com.");
  }
  const config: ServerConfig = {
    policy,
    provider,
    sessionKeys,
    accessCodes: accessCodes.filter((c) => !revokedCodeIds.includes(c.id)),
    revokedCodeIds,
    sessionsValidAfter: Number.isNaN(sessionsValidAfter) ? 0 : sessionsValidAfter,
    sessionTtlSeconds: integer(env, "LLM_SESSION_TTL_SECONDS", CONFIG_BOUNDS.sessionTtlSeconds, problems),
    maxBodyBytes: integer(env, "LLM_MAX_BODY_BYTES", CONFIG_BOUNDS.maxBodyBytes, problems),
    allowedOrigins,
    instanceRequestsPerMinute: integer(env, "LLM_INSTANCE_REQUESTS_PER_MINUTE", CONFIG_BOUNDS.instanceRequestsPerMinute, problems),
    accessAttemptsPerMinute: integer(env, "LLM_ACCESS_ATTEMPTS_PER_MINUTE", CONFIG_BOUNDS.accessAttemptsPerMinute, problems),
    uploadTimeoutMs: integer(env, "LLM_UPLOAD_TIMEOUT_MS", CONFIG_BOUNDS.uploadTimeoutMs, problems),
  };
  return problems.length > 0 ? { enabled: false, reason: "misconfigured", problems } : { enabled: true, config };
}

/** The live configuration, read when a request arrives (never at import or build time). */
export function readServerConfig(): ConfigResult {
  return parseServerConfig(process.env);
}
// #endregion
