/**
 * Educational example data for Module 03: Positional Encoding, shared by the Learn lesson and
 * (later) the Experiment. Token vectors, queries and keys here are small hand-made values chosen
 * to make the arithmetic readable. No trained model produced them. Sinusoidal values are not
 * example data: they are computed from the formula by lib/positional/sinusoidal.ts.
 */
import type { Vector } from "../../lib/embeddings/vector-math";

/** Three hand-made 4-dimensional token embeddings for the “dog bites man” example. */
export const ORDER_TOKENS = ["dog", "bites", "man"] as const;
export type OrderToken = (typeof ORDER_TOKENS)[number];

export const ORDER_EMBEDDINGS: Readonly<Record<OrderToken, Vector>> = {
  dog: [0.9, 0.1, 0.3, -0.2],
  bites: [-0.1, 0.8, -0.3, 0.4],
  man: [0.7, 0.2, -0.5, 0.1],
};

/** The model dimension used for the small worked examples. */
export const SMALL_D = 4;

/** A 2D query and key for the RoPE rotation picture (d = 2, so θ₀ = 1 radian per position). */
export const ROPE_2D = { query: [1, 0.5], key: [0.8, 0.6], queryPosition: 1, keyPosition: 2 } as const;

/** A 4D query and key for the RoPE score table (d = 4, θ = [1, 0.01]). */
export const ROPE_4D = { query: [1, 0.5, 0.2, -0.4], key: [0.8, 0.6, -0.3, 0.5] } as const;

/** (m, n) position pairs for the RoPE score table: the first four share the offset n − m = 1. */
export const ROPE_POSITION_PAIRS: readonly (readonly [number, number])[] = [
  [0, 1],
  [3, 4],
  [10, 11],
  [500, 501],
  [0, 0],
  [0, 3],
  [10, 13],
  [3, 0],
];

/**
 * The Sequence Order explorer's vocabulary: the three tokens above plus two more, so sequences
 * can repeat a token (“the dog bites the man”). Hand-made 4-dimensional values.
 */
export const ORDER_VOCABULARY = ["the", "dog", "bites", "man", "big"] as const;
export type OrderVocabularyToken = (typeof ORDER_VOCABULARY)[number];

export const ORDER_VOCABULARY_EMBEDDINGS: Readonly<Record<OrderVocabularyToken, Vector>> = {
  ...ORDER_EMBEDDINGS,
  the: [0.1, -0.3, 0.2, 0.05],
  big: [0.4, -0.1, 0.6, 0.3],
};

/**
 * Hand-made 4 × 2 query and key projections for the complete-pipeline lesson (d_model = 4,
 * d_k = 2). In a trained model Wq and Wk are learned parameters; these are chosen only so the
 * arithmetic stays readable.
 */
export const PIPELINE_WQ: readonly Vector[] = [
  [0.5, 0.1],
  [0.2, 0.6],
  [-0.3, 0.4],
  [0.1, -0.2],
];

export const PIPELINE_WK: readonly Vector[] = [
  [0.4, -0.2],
  [0.3, 0.5],
  [0.1, 0.3],
  [-0.2, 0.6],
];
