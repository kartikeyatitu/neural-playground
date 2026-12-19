/**
 * The Self-Attention worked example: three tokens, d_model = 3, d_k = 4 (so √d_k = 2), d_v = 2.
 *
 * Only the INPUTS are stored here. Q, K, V, the scores, the weights and the outputs shown in the
 * lesson, lab and course are always computed from these by lib/attention, never typed by hand.
 * The weights are small hand-chosen numbers for teaching, not trained parameters.
 */

/** X [3, 3]: one row per token. */
export const EXAMPLE_X = [
  [1, 0, 1],
  [0, 2, 0],
  [1, 1, 0],
] as const;

/** Wq [3, 4]: d_model → d_k. */
export const EXAMPLE_WQ = [
  [1, 0, 1, 1],
  [-1, 0, 1, 0],
  [0, 1, 0, 0],
] as const;

/** Wk [3, 4]: d_model → d_k. */
export const EXAMPLE_WK = [
  [0, -1, 1, 1],
  [1, 0, 1, 0],
  [-1, 0, 0, 0],
] as const;

/** Wv [3, 2]: d_model → d_v. */
export const EXAMPLE_WV = [
  [0, 2],
  [2, 1],
  [0, 1],
] as const;

export const EXAMPLE_WEIGHTS = { wq: EXAMPLE_WQ, wk: EXAMPLE_WK, wv: EXAMPLE_WV } as const;

/** Labels for the worked example's three positions. Neutral on purpose: the vectors are hand-made, not real words. */
export const EXAMPLE_TOKENS = ["t₀", "t₁", "t₂"] as const;

/**
 * ILLUSTRATIVE attention from “it” in two sentences that differ in one word. These weights are
 * hand-made to show the idea that context changes what a token attends to; they are not taken from
 * a trained model, and no particular head of a real model is claimed to produce them. Word-level
 * tokens are used for readability (a real tokenizer may split differently, Module 01).
 */
export const IT_TOKENS_TIRED = ["The", "animal", "didn't", "cross", "the", "street", "because", "it", "was", "too", "tired"] as const;
export const IT_TOKENS_WIDE = ["The", "animal", "didn't", "cross", "the", "street", "because", "it", "was", "too", "wide"] as const;
export const IT_FOCUS = 7;
export const IT_WEIGHTS_TIRED = [0.03, 0.46, 0.03, 0.04, 0.02, 0.08, 0.03, 0.12, 0.04, 0.05, 0.1] as const;
export const IT_WEIGHTS_WIDE = [0.03, 0.08, 0.03, 0.05, 0.03, 0.44, 0.03, 0.13, 0.04, 0.05, 0.09] as const;
