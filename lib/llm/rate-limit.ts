/**
 * A pure, bounded token-bucket rate limiter. State in, state out: no timers, no clock reads (`now` is
 * passed in), no Map or Set. The server keeps one state value per instance; serverless instances do
 * not share memory, so this limit is per instance and best effort (see the architecture document).
 *
 * Storage is bounded by `maxKeys`. When a new key arrives and the table is full, only buckets that
 * have refilled completely are evicted: a full bucket behaves exactly like a missing one, so eviction
 * never gives anyone extra requests. If no bucket is full, the new key is refused ("capacity"), which
 * fails closed instead of growing memory or resetting someone's limit.
 */

// #region rate-limit-types
export interface RateLimitConfig {
  /** Bucket size: requests allowed in a burst. */
  readonly capacity: number;
  /** Tokens added per minute. */
  readonly refillPerMinute: number;
  /** At most this many keys are tracked. */
  readonly maxKeys: number;
  /** Longer keys are refused, so a caller cannot make one entry arbitrarily large. */
  readonly maxKeyLength: number;
}

export interface Bucket {
  readonly key: string;
  readonly tokens: number;
  readonly updatedAt: number;
}

export interface RateLimitState {
  readonly buckets: readonly Bucket[];
}

export type TakeResult =
  | { readonly allowed: true; readonly state: RateLimitState; readonly remaining: number }
  | { readonly allowed: false; readonly state: RateLimitState; readonly reason: "rate-limited" | "capacity"; readonly retryAfterMs: number }
  | { readonly allowed: false; readonly state: RateLimitState; readonly reason: "invalid-key" | "invalid-config"; readonly retryAfterMs: null };

export const EMPTY_RATE_LIMIT_STATE: RateLimitState = { buckets: [] };
// #endregion

// #region rate-limit-take
const MS_PER_MINUTE = 60_000;

export function validRateLimitConfig(c: RateLimitConfig): boolean {
  return [c.capacity, c.maxKeys, c.maxKeyLength].every((n) => Number.isSafeInteger(n) && n >= 1) && Number.isFinite(c.refillPerMinute) && c.refillPerMinute > 0;
}

/** Tokens after refilling up to `now`. A clock that goes backwards adds nothing. */
export function refilled(bucket: Bucket, now: number, config: RateLimitConfig): number {
  const elapsed = Math.max(0, now - bucket.updatedAt);
  return Math.min(config.capacity, bucket.tokens + (elapsed * config.refillPerMinute) / MS_PER_MINUTE);
}

const msUntil = (tokens: number, target: number, config: RateLimitConfig) => Math.ceil(((target - tokens) * MS_PER_MINUTE) / config.refillPerMinute);

/**
 * Takes one token for `key` at time `now` (milliseconds). O(n) in tracked keys, n ≤ maxKeys:
 * one linear search, and one pass to prune full buckets when the table is full.
 */
export function take(state: RateLimitState, key: string, now: number, config: RateLimitConfig): TakeResult {
  if (!validRateLimitConfig(config) || !Number.isFinite(now)) return { allowed: false, state, reason: "invalid-config", retryAfterMs: null };
  if (key === "" || key.length > config.maxKeyLength) return { allowed: false, state, reason: "invalid-key", retryAfterMs: null };

  const bucket = state.buckets.find((b) => b.key === key);
  if (bucket) {
    const tokens = refilled(bucket, now, config);
    const at = Math.max(now, bucket.updatedAt);
    const allowed = tokens >= 1;
    const next: Bucket = { key, tokens: allowed ? tokens - 1 : tokens, updatedAt: at };
    const updated = { buckets: state.buckets.map((b) => (b === bucket ? next : b)) };
    return allowed ? { allowed: true, state: updated, remaining: Math.floor(next.tokens) } : { allowed: false, state: updated, reason: "rate-limited", retryAfterMs: msUntil(tokens, 1, config) };
  }

  // A new key. Make room if needed by dropping buckets that are indistinguishable from absent ones.
  let buckets = state.buckets;
  if (buckets.length >= config.maxKeys) {
    buckets = buckets.filter((b) => refilled(b, now, config) < config.capacity);
    if (buckets.length >= config.maxKeys) {
      const soonest = Math.min(...buckets.map((b) => msUntil(refilled(b, now, config), config.capacity, config)));
      return { allowed: false, state: { buckets }, reason: "capacity", retryAfterMs: Math.max(1, soonest) };
    }
  }
  return { allowed: true, state: { buckets: [...buckets, { key, tokens: config.capacity - 1, updatedAt: now }] }, remaining: config.capacity - 1 };
}
// #endregion
