import { describe, expect, it } from "vitest";
import { acquire, EMPTY_CONCURRENCY_STATE, release, type ConcurrencyConfig } from "./concurrency";
import { EMPTY_RATE_LIMIT_STATE, take, type RateLimitConfig, type RateLimitState } from "./rate-limit";

const config: RateLimitConfig = { capacity: 3, refillPerMinute: 10, maxKeys: 2, maxKeyLength: 16 };
/** Takes repeatedly, threading state through, and returns each outcome. */
function run(steps: readonly (readonly [string, number])[], c: RateLimitConfig = config, start: RateLimitState = EMPTY_RATE_LIMIT_STATE) {
  let state = start;
  return {
    outcomes: steps.map(([key, now]) => {
      const r = take(state, key, now, c);
      state = r.state;
      return r.allowed ? "ok" : r.reason;
    }),
    final: () => state,
  };
}

// #region tests-limits
describe("token-bucket rate limiter", () => {
  it("allows a burst of `capacity`, then refuses with the time until the next token", () => {
    expect(run([["a", 0], ["a", 0], ["a", 0], ["a", 0]]).outcomes).toEqual(["ok", "ok", "ok", "rate-limited"]);
    let state = EMPTY_RATE_LIMIT_STATE;
    for (let i = 0; i < 3; i += 1) state = take(state, "a", 0, config).state;
    // 10 tokens per minute: one token every 6,000 ms.
    expect(take(state, "a", 0, config)).toMatchObject({ allowed: false, retryAfterMs: 6_000 });
    expect(take(state, "a", 5_999, config).allowed).toBe(false);
    expect(take(state, "a", 6_000, config).allowed).toBe(true);
  });

  it("refills continuously and never above capacity", () => {
    const { outcomes } = run([["a", 0], ["a", 0], ["a", 0], ["a", 600_000], ["a", 600_000], ["a", 600_000], ["a", 600_000]]);
    expect(outcomes).toEqual(["ok", "ok", "ok", "ok", "ok", "ok", "rate-limited"]);
  });

  it("keeps keys independent", () => {
    expect(run([["a", 0], ["a", 0], ["a", 0], ["b", 0], ["a", 0]]).outcomes).toEqual(["ok", "ok", "ok", "ok", "rate-limited"]);
  });

  it("does not grant tokens when the clock goes backwards", () => {
    const { outcomes } = run([["a", 10_000], ["a", 10_000], ["a", 10_000], ["a", 0], ["a", 5_000]]);
    expect(outcomes).toEqual(["ok", "ok", "ok", "rate-limited", "rate-limited"]);
  });

  it("stays within maxKeys: evicts only fully refilled buckets, otherwise fails closed", () => {
    // Two keys fill the table; a third is refused while both buckets are partly used.
    const busy = run([["a", 0], ["b", 3_000], ["c", 3_000]]);
    expect(busy.outcomes).toEqual(["ok", "ok", "capacity"]);
    expect(busy.final().buckets).toHaveLength(2);
    // At 6,000 ms a's bucket is full again (one token per 6,000 ms), so it is indistinguishable from
    // absent and can go; b, used at 3,000 ms, is still half a token short and must stay.
    const later = run([["c", 6_000]], config, busy.final());
    expect(later.outcomes).toEqual(["ok"]);
    expect(later.final().buckets.map((b) => b.key).sort()).toEqual(["b", "c"]);
  });

  it("does not let eviction reset a limited key", () => {
    // a is exhausted; filling the table with other keys cannot evict a and refill it early.
    const { outcomes } = run([["a", 0], ["a", 0], ["a", 0], ["b", 0], ["c", 0], ["a", 0]]);
    expect(outcomes).toEqual(["ok", "ok", "ok", "ok", "capacity", "rate-limited"]);
  });

  it("rejects bad keys and bad configuration without changing state", () => {
    expect(take(EMPTY_RATE_LIMIT_STATE, "", 0, config)).toMatchObject({ allowed: false, reason: "invalid-key" });
    expect(take(EMPTY_RATE_LIMIT_STATE, "k".repeat(17), 0, config)).toMatchObject({ allowed: false, reason: "invalid-key" });
    for (const bad of [{ ...config, capacity: 0 }, { ...config, refillPerMinute: Number.NaN }, { ...config, maxKeys: 1.5 }]) expect(take(EMPTY_RATE_LIMIT_STATE, "a", 0, bad)).toMatchObject({ allowed: false, reason: "invalid-config" });
    expect(take(EMPTY_RATE_LIMIT_STATE, "a", Number.NaN, config)).toMatchObject({ allowed: false, reason: "invalid-config" });
  });

  it("never stores more than maxKeys under a flood of distinct keys", () => {
    let state = EMPTY_RATE_LIMIT_STATE;
    const big: RateLimitConfig = { ...config, maxKeys: 50 };
    for (let i = 0; i < 5_000; i += 1) state = take(state, `k${i}`, i, big).state;
    expect(state.buckets.length).toBeLessThanOrEqual(50);
  });
});

describe("concurrency leases", () => {
  const c: ConcurrencyConfig = { perKey: 1, total: 2, leaseMs: 1_000 };

  it("allows one request per session and a bounded total per instance", () => {
    const a = acquire(EMPTY_CONCURRENCY_STATE, "s1", "r1", 0, c);
    expect(a.acquired).toBe(true);
    expect(acquire(a.state, "s1", "r2", 0, c)).toMatchObject({ acquired: false, reason: "session-busy" });
    const b = acquire(a.state, "s2", "r3", 0, c);
    expect(acquire(b.state, "s3", "r4", 0, c)).toMatchObject({ acquired: false, reason: "instance-busy" });
  });

  it("frees a slot on release, and release is idempotent", () => {
    const a = acquire(EMPTY_CONCURRENCY_STATE, "s1", "r1", 0, c);
    const released = release(a.state, "r1");
    expect(released.leases).toEqual([]);
    expect(release(released, "r1")).toBe(released);
    expect(acquire(released, "s1", "r2", 0, c).acquired).toBe(true);
  });

  it("expires leaked leases so a crashed request cannot block the session", () => {
    const a = acquire(EMPTY_CONCURRENCY_STATE, "s1", "r1", 0, c);
    expect(acquire(a.state, "s1", "r2", 999, c).acquired).toBe(false);
    expect(acquire(a.state, "s1", "r2", 1_000, c)).toMatchObject({ acquired: true, state: { leases: [{ id: "r2" }] } });
  });

  it("rejects duplicate lease ids and invalid input", () => {
    const a = acquire(EMPTY_CONCURRENCY_STATE, "s1", "r1", 0, { ...c, perKey: 2 });
    expect(acquire(a.state, "s1", "r1", 0, { ...c, perKey: 2 })).toMatchObject({ acquired: false, reason: "duplicate-lease" });
    expect(acquire(EMPTY_CONCURRENCY_STATE, "", "r", 0, c)).toMatchObject({ acquired: false, reason: "invalid" });
    expect(acquire(EMPTY_CONCURRENCY_STATE, "s", "r", 0, { ...c, total: 0 })).toMatchObject({ acquired: false, reason: "invalid" });
  });
});
// #endregion
