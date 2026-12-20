/**
 * The Multi-Head Attention worked example: three tokens, d_model = 8, h = 2 heads,
 * d_k = d_v = 4 per head (so √d_k = 2 and the scale is 1/2).
 *
 * Only the INPUTS are stored here. Every projection, score, weight and output shown in the lesson,
 * lab and course is computed from these by lib/attention, never typed by hand. The weights are
 * hand-chosen 0/±1 matrices so each step can be checked on paper; they are not trained parameters,
 * and the two heads' different behaviour is built in by construction, not learned.
 *
 * Write a token row as x = [a | b], its first four and last four numbers.
 *   Head 1: Q₁ = a, K₁ = a with neighbouring coordinates swapped, V₁ = b.
 *   Head 2: Q₂ = b, K₂ = b,                                       V₂ = a.
 *   W_O:    output = [head₁ + head₂ | head₁ − head₂], so every output number mixes both heads.
 */

/** X [3, 8]: one row per token. */
export const MULTI_HEAD_X = [
  [1, 0, 1, 0, 0, 1, 0, 1],
  [0, 1, 0, 1, 1, 0, 0, 1],
  [1, 1, 0, 0, 0, 0, 1, 1],
] as const;

export const MULTI_HEAD_TOKENS = ["t₀", "t₁", "t₂"] as const;

export const MULTI_HEAD_CONFIG = { dModel: 8, heads: 2 } as const;

/** Wq [8, 8] (packed h·d_k): head 1 reads a, head 2 reads b. */
export const MULTI_HEAD_WQ = [
  [1, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 0, 0, 0],
  [0, 0, 1, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 0],
  [0, 0, 0, 0, 1, 0, 0, 0],
  [0, 0, 0, 0, 0, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 1, 0],
  [0, 0, 0, 0, 0, 0, 0, 1],
] as const;

/** Wk [8, 8] (packed h·d_k): head 1 reads a with pairs swapped [a₁, a₀, a₃, a₂]; head 2 reads b. */
export const MULTI_HEAD_WK = [
  [0, 1, 0, 0, 0, 0, 0, 0],
  [1, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 0],
  [0, 0, 1, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 1, 0, 0, 0],
  [0, 0, 0, 0, 0, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 1, 0],
  [0, 0, 0, 0, 0, 0, 0, 1],
] as const;

/** Wv [8, 8] (packed h·d_v): head 1's values are b, head 2's values are a. */
export const MULTI_HEAD_WV = [
  [0, 0, 0, 0, 1, 0, 0, 0],
  [0, 0, 0, 0, 0, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 1, 0],
  [0, 0, 0, 0, 0, 0, 0, 1],
  [1, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 0, 0, 0],
  [0, 0, 1, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 0],
] as const;

/** W_O [8, 8] (h·d_v → d_model): output = [head₁ + head₂ | head₁ − head₂]. */
export const MULTI_HEAD_WO = [
  [1, 0, 0, 0, 1, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0],
  [0, 0, 1, 0, 0, 0, 1, 0],
  [0, 0, 0, 1, 0, 0, 0, 1],
  [1, 0, 0, 0, -1, 0, 0, 0],
  [0, 1, 0, 0, 0, -1, 0, 0],
  [0, 0, 1, 0, 0, 0, -1, 0],
  [0, 0, 0, 1, 0, 0, 0, -1],
] as const;

export const MULTI_HEAD_WEIGHTS = { wq: MULTI_HEAD_WQ, wk: MULTI_HEAD_WK, wv: MULTI_HEAD_WV, wo: MULTI_HEAD_WO } as const;
