import "server-only";

/**
 * Per-instance state for the pure M1 limiters (rate-limit.ts, concurrency.ts). Each namespace has its
 * own bounded table, because eviction in a token bucket depends on that namespace's settings.
 *
 * JavaScript runs one callback at a time, so each read-modify-write below completes before another
 * request's code runs: no locks are needed inside one instance. Across instances nothing is shared:
 * on Vercel every function instance has its own store, so these limits are per instance, best effort,
 * and not a platform-wide spending cap.
 */
import { acquire, EMPTY_CONCURRENCY_STATE, release, type AcquireResult, type ConcurrencyConfig, type ConcurrencyState } from "../llm/concurrency";
import { EMPTY_RATE_LIMIT_STATE, take, type RateLimitConfig, type RateLimitState, type TakeResult } from "../llm/rate-limit";

// #region limiter-store
export type RateNamespace = "session" | "instance" | "access";

export interface LimiterStore {
  take(namespace: RateNamespace, key: string, now: number, config: RateLimitConfig): TakeResult;
  acquire(key: string, leaseId: string, now: number, config: ConcurrencyConfig): AcquireResult;
  /** Idempotent: releasing an unknown or already released lease does nothing. */
  release(leaseId: string): void;
  /** Sizes only, for tests and diagnostics. */
  size(): { readonly session: number; readonly instance: number; readonly access: number; readonly leases: number };
}

export function createLimiterStore(): LimiterStore {
  const rates: Record<RateNamespace, RateLimitState> = { session: EMPTY_RATE_LIMIT_STATE, instance: EMPTY_RATE_LIMIT_STATE, access: EMPTY_RATE_LIMIT_STATE };
  let leases: ConcurrencyState = EMPTY_CONCURRENCY_STATE;
  return {
    take(namespace, key, now, config) {
      const result = take(rates[namespace], key, now, config);
      rates[namespace] = result.state;
      return result;
    },
    acquire(key, leaseId, now, config) {
      const result = acquire(leases, key, leaseId, now, config);
      leases = result.state;
      return result;
    },
    release(leaseId) {
      leases = release(leases, leaseId);
    },
    size() {
      return { session: rates.session.buckets.length, instance: rates.instance.buckets.length, access: rates.access.buckets.length, leases: leases.leases.length };
    },
  };
}
// #endregion
