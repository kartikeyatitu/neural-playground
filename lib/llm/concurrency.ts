/**
 * Pure, bounded concurrency limits: how many requests may be in flight at once per session and per
 * server instance. Each request holds a lease with an expiry, so a lease that is never released (a
 * crashed handler) frees itself instead of blocking the session forever. Storage is bounded by the
 * instance limit: a full table refuses new leases.
 */

// #region concurrency
export interface ConcurrencyConfig {
  readonly perKey: number;
  readonly total: number;
  /** Lease lifetime; should exceed the request timeout so live requests never lose their lease. */
  readonly leaseMs: number;
}

export interface Lease {
  readonly id: string;
  readonly key: string;
  readonly expiresAt: number;
}

export interface ConcurrencyState {
  readonly leases: readonly Lease[];
}

export const EMPTY_CONCURRENCY_STATE: ConcurrencyState = { leases: [] };

export type AcquireResult =
  | { readonly acquired: true; readonly state: ConcurrencyState; readonly lease: Lease }
  | { readonly acquired: false; readonly state: ConcurrencyState; readonly reason: "session-busy" | "instance-busy" | "duplicate-lease" | "invalid" };

const validConfig = (c: ConcurrencyConfig) => Number.isSafeInteger(c.perKey) && c.perKey >= 1 && Number.isSafeInteger(c.total) && c.total >= c.perKey && Number.isSafeInteger(c.leaseMs) && c.leaseMs >= 1;

/** Drops expired leases, then checks the per-key and total limits. O(n), n ≤ total. */
export function acquire(state: ConcurrencyState, key: string, leaseId: string, now: number, config: ConcurrencyConfig): AcquireResult {
  if (!validConfig(config) || !Number.isFinite(now) || key === "" || leaseId === "") return { acquired: false, state, reason: "invalid" };
  const live = state.leases.filter((l) => l.expiresAt > now);
  const pruned = { leases: live };
  if (live.some((l) => l.id === leaseId)) return { acquired: false, state: pruned, reason: "duplicate-lease" };
  if (live.filter((l) => l.key === key).length >= config.perKey) return { acquired: false, state: pruned, reason: "session-busy" };
  if (live.length >= config.total) return { acquired: false, state: pruned, reason: "instance-busy" };
  const lease: Lease = { id: leaseId, key, expiresAt: now + config.leaseMs };
  return { acquired: true, state: { leases: [...live, lease] }, lease };
}

/** Releases a lease. Releasing an unknown or already-expired lease changes nothing (idempotent). */
export function release(state: ConcurrencyState, leaseId: string): ConcurrencyState {
  return state.leases.some((l) => l.id === leaseId) ? { leases: state.leases.filter((l) => l.id !== leaseId) } : state;
}
// #endregion
