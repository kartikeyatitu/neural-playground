/**
 * Request policy: the limits that bound what one request, one session and one server instance can
 * spend. Pure data and pure functions. The server will build a policy from configuration and check
 * every request with `checkPolicy` before any provider call; a policy that fails `validatePolicy`
 * must disable generation rather than run with unsafe limits.
 */
import { EFFORT_LEVELS, type EffortLevel, type LlmFieldError, type LlmRequest } from "./contract";
import type { ConcurrencyConfig } from "./concurrency";
import { findModel, type ModelCapabilities } from "./models";
import type { RateLimitConfig } from "./rate-limit";

// #region request-policy
export interface RequestPolicy {
  /** Kill switch. Off unless configuration turns it on. */
  readonly enabled: boolean;
  /** Model ids that may be used; each must exist in the capability registry. */
  readonly allowedModels: readonly string[];
  readonly defaultModel: string;
  /** Effort levels allowed regardless of what a model supports (the expensive levels can be withheld). */
  readonly allowedEffort: readonly EffortLevel[];
  readonly maxMessages: number;
  /** Unicode code points, across the system prompt and every message. */
  readonly maxInputCharacters: number;
  readonly maxMessageCharacters: number;
  /** Upper bound for settings.maxOutputTokens; the model's own maximum also applies. */
  readonly maxOutputTokens: number;
  readonly streamingEnabled: boolean;
  /** Whole-request deadline, retries included. */
  readonly requestTimeoutMs: number;
  /** Streaming only: abort when no event arrives for this long. */
  readonly streamIdleTimeoutMs: number;
  /** Provider retries for retryable errors (429, 5xx, connection). The first attempt is not counted. */
  readonly maxProviderRetries: number;
  /** Requests in flight at once, per session and per server instance. */
  readonly maxConcurrentPerSession: number;
  readonly maxConcurrentPerInstance: number;
  /** Token bucket per session: capacity and refill per minute. */
  readonly requestsPerMinute: number;
  readonly burst: number;
  /** Hard bound on limiter memory: tracked keys per server instance. */
  readonly maxTrackedKeys: number;
}

/** Hard ceilings the configuration can never exceed, whatever the environment says. */
export const POLICY_CEILINGS = {
  maxMessages: 100,
  maxInputCharacters: 200_000,
  maxOutputTokens: 16_000,
  requestTimeoutMs: 120_000,
  maxProviderRetries: 2,
  maxConcurrentPerSession: 4,
  maxConcurrentPerInstance: 64,
  requestsPerMinute: 120,
  maxTrackedKeys: 10_000,
} as const;

/** Starting values from the architecture proposal. Disabled by default. */
export const DEFAULT_POLICY: RequestPolicy = {
  enabled: false,
  allowedModels: ["claude-haiku-5-5", "claude-sonnet-5-6"],
  defaultModel: "claude-haiku-5-5",
  allowedEffort: ["low", "medium", "high"],
  maxMessages: 20,
  maxInputCharacters: 20_000,
  maxMessageCharacters: 10_000,
  maxOutputTokens: 2_048,
  streamingEnabled: false,
  requestTimeoutMs: 30_000,
  streamIdleTimeoutMs: 15_000,
  maxProviderRetries: 1,
  maxConcurrentPerSession: 1,
  maxConcurrentPerInstance: 8,
  requestsPerMinute: 10,
  burst: 3,
  maxTrackedKeys: 1_000,
};
// #endregion

// #region validate-policy
const wholeInRange = (n: number, min: number, max: number) => Number.isSafeInteger(n) && n >= min && n <= max;

/** Problems with a policy itself. Any problem means: do not enable generation. */
export function validatePolicy(policy: RequestPolicy, registry?: readonly ModelCapabilities[]): string[] {
  const problems: string[] = [];
  const range = (name: keyof RequestPolicy, value: number, min: number, max: number) => {
    if (!wholeInRange(value, min, max)) problems.push(`${name} must be a whole number from ${min} to ${max}.`);
  };
  if (policy.allowedModels.length === 0) problems.push("allowedModels must list at least one model.");
  for (const id of policy.allowedModels) if (!findModel(id, registry)) problems.push(`allowedModels contains "${id}", which is not in the capability registry.`);
  if (!policy.allowedModels.includes(policy.defaultModel)) problems.push("defaultModel must be one of allowedModels.");
  if (policy.allowedEffort.length === 0) problems.push("allowedEffort must list at least one level.");
  for (const level of policy.allowedEffort) if (!EFFORT_LEVELS.includes(level)) problems.push(`allowedEffort contains an unknown level "${String(level)}".`);
  range("maxMessages", policy.maxMessages, 1, POLICY_CEILINGS.maxMessages);
  range("maxInputCharacters", policy.maxInputCharacters, 1, POLICY_CEILINGS.maxInputCharacters);
  range("maxMessageCharacters", policy.maxMessageCharacters, 1, policy.maxInputCharacters);
  range("maxOutputTokens", policy.maxOutputTokens, 1, POLICY_CEILINGS.maxOutputTokens);
  range("requestTimeoutMs", policy.requestTimeoutMs, 1_000, POLICY_CEILINGS.requestTimeoutMs);
  range("streamIdleTimeoutMs", policy.streamIdleTimeoutMs, 1_000, policy.requestTimeoutMs);
  range("maxProviderRetries", policy.maxProviderRetries, 0, POLICY_CEILINGS.maxProviderRetries);
  range("maxConcurrentPerSession", policy.maxConcurrentPerSession, 1, POLICY_CEILINGS.maxConcurrentPerSession);
  range("maxConcurrentPerInstance", policy.maxConcurrentPerInstance, policy.maxConcurrentPerSession, POLICY_CEILINGS.maxConcurrentPerInstance);
  range("requestsPerMinute", policy.requestsPerMinute, 1, POLICY_CEILINGS.requestsPerMinute);
  range("burst", policy.burst, 1, policy.requestsPerMinute);
  range("maxTrackedKeys", policy.maxTrackedKeys, 1, POLICY_CEILINGS.maxTrackedKeys);
  return problems;
}
// #endregion

// #region execution-limits
/**
 * The part of the server's policy the Prompt Studio may know: what a request is allowed to ask for.
 * Nothing secret and nothing about how requests are throttled (rate, burst, concurrency, deadlines).
 * The server publishes it with the session status; the Studio uses it only to offer valid settings
 * and give instant feedback. The server still checks every request against its full policy.
 */
export interface ExecutionLimits {
  readonly allowedModels: readonly string[];
  readonly defaultModel: string;
  readonly allowedEffort: readonly EffortLevel[];
  readonly maxOutputTokens: number;
  readonly maxMessages: number;
  readonly maxInputCharacters: number;
  readonly maxMessageCharacters: number;
  /** Whether a request may ask for `stream: true` (the server's LLM_STREAMING_ENABLED). */
  readonly streaming: boolean;
}

export function executionLimits(policy: RequestPolicy): ExecutionLimits {
  const { allowedModels, defaultModel, allowedEffort, maxOutputTokens, maxMessages, maxInputCharacters, maxMessageCharacters, streamingEnabled } = policy;
  return { allowedModels, defaultModel, allowedEffort, maxOutputTokens, maxMessages, maxInputCharacters, maxMessageCharacters, streaming: streamingEnabled };
}

/** A policy that applies published limits on top of a base (the base supplies the throttling fields). */
export function policyWithLimits(base: RequestPolicy, limits: ExecutionLimits): RequestPolicy {
  const { allowedModels, defaultModel, allowedEffort, maxOutputTokens, maxMessages, maxInputCharacters, maxMessageCharacters, streaming } = limits;
  return { ...base, allowedModels, defaultModel, allowedEffort, maxOutputTokens, maxMessages, maxInputCharacters, maxMessageCharacters, streamingEnabled: streaming };
}
// #endregion

/** Limiter settings derived from the policy, so the limits live in one place. */
export function limiterConfigs(policy: RequestPolicy): { readonly rate: RateLimitConfig; readonly concurrency: ConcurrencyConfig } {
  return {
    rate: { capacity: policy.burst, refillPerMinute: policy.requestsPerMinute, maxKeys: policy.maxTrackedKeys, maxKeyLength: 128 },
    // A lease outlives the request deadline, so only leases of crashed requests ever expire.
    concurrency: { perKey: policy.maxConcurrentPerSession, total: policy.maxConcurrentPerInstance, leaseMs: policy.requestTimeoutMs + 5_000 },
  };
}

// #region check-policy
/**
 * The effort level a request would run at: the requested level, or the model's default when the
 * request omits it (undefined for models without effort). Policy checks and the adapter both use
 * this, so an omitted setting can never select a level the policy withholds.
 */
export function effectiveEffort(request: LlmRequest, model: ModelCapabilities): EffortLevel | undefined {
  return request.settings.effort ?? model.effort?.defaultLevel;
}

/** Code points without allocating an array: the UTF-16 length minus one per surrogate pair. */
export function codePointLength(text: string): number {
  let pairs = 0;
  for (let i = 0; i < text.length; i += 1) {
    const unit = text.charCodeAt(i);
    if (unit >= 0xd800 && unit <= 0xdbff) {
      const next = text.charCodeAt(i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) {
        pairs += 1;
        i += 1;
      }
    }
  }
  return text.length - pairs;
}

/**
 * Policy checks for a request that already passed `parseLlmRequest`. Returns field errors (empty when
 * allowed). The disabled check comes first so a disabled deployment reveals nothing else.
 */
export function checkPolicy(request: LlmRequest, policy: RequestPolicy, registry?: readonly ModelCapabilities[]): { readonly allowed: true } | { readonly allowed: false; readonly disabled: boolean; readonly errors: readonly LlmFieldError[] } {
  if (!policy.enabled) return { allowed: false, disabled: true, errors: [{ path: "", message: "Model execution is turned off." }] };
  const errors = checkLimits(request, policy, registry);
  return errors.length === 0 ? { allowed: true } : { allowed: false, disabled: false, errors };
}

/**
 * The limit checks alone, without the kill switch: the allowlist, sizes, output tokens, effective
 * effort and streaming. The Prompt Studio uses this for live feedback while execution is off; the
 * server uses checkPolicy, which checks the kill switch first.
 */
export function checkLimits(request: LlmRequest, policy: RequestPolicy, registry?: readonly ModelCapabilities[]): LlmFieldError[] {
  const errors: LlmFieldError[] = [];
  const model = findModel(request.model, registry);
  if (!policy.allowedModels.includes(request.model) || !model) errors.push({ path: "model", message: `"${request.model}" is not an allowed model.` });
  if (request.messages.length > policy.maxMessages) errors.push({ path: "messages", message: `At most ${policy.maxMessages} messages are allowed.` });
  let total = codePointLength(request.system ?? "");
  request.messages.forEach((m, i) => {
    const length = codePointLength(m.content);
    total += length;
    if (length > policy.maxMessageCharacters) errors.push({ path: `messages[${i}].content`, message: `A message can have at most ${policy.maxMessageCharacters} characters.` });
  });
  if (total > policy.maxInputCharacters) errors.push({ path: "messages", message: `The system prompt and messages can have at most ${policy.maxInputCharacters} characters in total.` });
  const cap = Math.min(policy.maxOutputTokens, model?.maxOutputTokens ?? policy.maxOutputTokens);
  if (request.settings.maxOutputTokens > cap) errors.push({ path: "settings.maxOutputTokens", message: `maxOutputTokens can be at most ${cap}.` });
  // The level that would actually run: the requested one, or the model's default when omitted.
  const effort = model ? effectiveEffort(request, model) : request.settings.effort;
  if (effort !== undefined && !policy.allowedEffort.includes(effort)) {
    const source = request.settings.effort === undefined ? `${model?.displayName ?? "This model"}'s default effort "${effort}"` : `Effort "${effort}"`;
    errors.push({ path: "settings.effort", message: `${source} is not allowed here; choose ${policy.allowedEffort.join(", ")}.` });
  }
  if (request.stream && !policy.streamingEnabled) errors.push({ path: "stream", message: "Streaming is not enabled on this server." });
  else if (request.stream && model && !model.streaming) errors.push({ path: "stream", message: `${model.displayName} does not support streaming.` });
  return errors;
}
// #endregion
