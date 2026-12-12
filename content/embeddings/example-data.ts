import type { Vector } from "../../lib/embeddings/vector-math";

/**
 * Example data shared by the Embeddings Learn lesson and the Embeddings Experiment.
 *
 * Educational values: hand-picked so the arithmetic is easy to follow. Real embedding
 * tables are learned during training and have far more rows and columns. Every page
 * that shows these numbers labels them as examples.
 */

/** Toy vocabulary: the token ID is the index. */
export const EXAMPLE_VOCABULARY = ["<pad>", "the", "cat", "dog", "sat", "ran", "and"] as const;

/**
 * Toy embedding table E (7 tokens × 4 dimensions), hand-picked to look like a trained table:
 * "cat" and "dog" point in similar directions, as do "sat" and "ran". Row 0 (<pad>) is zero.
 */
export const EXAMPLE_EMBEDDINGS: readonly Vector[] = [
  [0.0, 0.0, 0.0, 0.0],
  [0.1, -0.3, 0.2, 0.05],
  [0.8, 0.1, -0.4, 0.3],
  [0.7, 0.2, -0.3, 0.4],
  [-0.2, 0.9, 0.1, -0.5],
  [-0.1, 0.8, 0.3, -0.4],
  [0.05, -0.1, 0.6, 0.2],
];

export const EXAMPLE_DIMENSIONS = ["dim 0", "dim 1", "dim 2", "dim 3"] as const;

/** The running example sentence: "the" appears twice on purpose. */
export const EXAMPLE_TOKENS = [
  { text: "the", id: 1 },
  { text: "cat", id: 2 },
  { text: "and", id: 6 },
  { text: "the", id: 1 },
  { text: "dog", id: 3 },
] as const;

/** Illustrative learned position table (one row per position), small values for readability. */
export const EXAMPLE_POSITIONS: readonly Vector[] = [
  [0.05, 0.0, 0.1, -0.05],
  [0.0, 0.1, 0.05, 0.0],
  [-0.05, 0.05, 0.0, 0.1],
  [0.1, -0.05, -0.05, 0.05],
  [0.0, 0.0, 0.1, 0.1],
];

/** Untrained rows: what "cat" and "dog" might look like straight after random initialisation. */
export const EXAMPLE_RANDOM_ROWS = {
  cat: [0.012, -0.031, 0.007, 0.025],
  dog: [-0.02, 0.004, 0.018, -0.011],
} as const;

/** One training step, in 2 dimensions so it fits on the page. */
export const TRAINING_STEP = {
  embedding: [0.5, -0.2],
  /** Output vectors that score each candidate next token. */
  outputs: { sat: [1.0, 0.0], ran: [0.0, 1.0] },
  learningRate: 0.5,
} as const;

/** 2D geometry examples. */
export const ANALOGY_POINTS = [
  { label: "man", x: 1.0, y: 3.0 },
  { label: "woman", x: 3.5, y: 3.8 },
  { label: "king", x: 2.0, y: 1.0 },
  { label: "queen", x: 4.5, y: 1.8 },
] as const;

export const COSINE_A: Vector = [1, 3];
export const COSINE_B: Vector = [3, 1];
