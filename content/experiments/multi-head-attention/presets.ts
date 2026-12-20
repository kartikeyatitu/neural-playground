/**
 * Inputs for the Multi-Head Attention Lab. Every value here is a small ILLUSTRATIVE input: either
 * hand-made (so a step can be checked on paper) or SYNTHETIC (generated from a fixed seed, so it is
 * the same on every visit). None of them is a trained parameter, and nothing here says what a head
 * “means”. Projections, scores, weights and outputs are always computed by lib/attention.
 */
import { MULTI_HEAD_WEIGHTS, MULTI_HEAD_X } from "../../multi-head-attention/example-data";

type Rows = readonly (readonly number[])[];
const copy = (rows: Rows): number[][] => rows.map((row) => [...row]);

// ── Deterministic synthetic values ──────────────────────────────────────────────

/**
 * A rows × columns matrix of values from {−1, −0.5, 0, 0.5, 1}, generated from `seed` by a small
 * fixed pseudo-random sequence (mulberry32). The same seed always gives the same matrix, so a
 * “synthetic” preset is reproducible and can be tested; it is not random at run time.
 */
export function syntheticMatrix(rows: number, columns: number, seed: number, scale = 1): number[][] {
  let state = seed >>> 0;
  const next = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const steps = [-1, -0.5, 0, 0.5, 1];
  return Array.from({ length: rows }, () => Array.from({ length: columns }, () => (steps[Math.floor(next() * steps.length)] ?? 0) * scale));
}

/** The identity matrix of size n. */
export function identity(n: number): number[][] {
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
}

// ── A d_model = 8 sequence of up to eight tokens (explorers 3, 4 and 6) ─────────

/** Longest sequence the d_model = 8 explorers offer. */
export const MAX_TOKENS = 8;
export const MODEL_WIDTH = 8;

/**
 * Eight hand-made token rows, d_model = 8. The first three are the lesson's worked example, so a
 * three-token sequence with the lesson weights reproduces every number in the Learn lesson.
 */
export const SEQUENCE_X: Rows = [
  ...MULTI_HEAD_X,
  [0, 0, 1, 1, 1, 0, 1, 0],
  [1, 0, 0, 1, 0, 1, 1, 0],
  [0, 1, 1, 0, 1, 1, 0, 0],
  [1, 0, 0, 0, 1, 0, 0, 1],
  [0, 0, 1, 0, 0, 1, 1, 1],
];

/** A learned position table for 8 positions, d_model = 8: synthetic, small (±0.25), not trained. */
export const LEARNED_TABLE_8: Rows = syntheticMatrix(MAX_TOKENS, MODEL_WIDTH, 808, 0.25);

/** Where a lab's packed projection weights come from. */
export type WeightSource = "lesson" | "synthetic-a" | "synthetic-b";

export const WEIGHT_SOURCES: readonly { value: WeightSource; label: string; description: string }[] = [
  {
    value: "lesson",
    label: "Lesson weights",
    description: "The Learn lesson's hand-made 0/1 matrices, built so that with two heads each head reads a different half of x. Designed, not learned.",
  },
  {
    value: "synthetic-a",
    label: "Synthetic A",
    description: "Values from {−1, −½, 0, ½, 1} generated from a fixed seed (11). Reproducible, but not trained: the heads' patterns mean nothing beyond these numbers.",
  },
  {
    value: "synthetic-b",
    label: "Synthetic B",
    description: "Another fixed seed (29), for comparing how much the patterns depend on the weights. Not trained.",
  },
];

/** Packed Wq, Wk, Wv [8 × 8]: with d_k = d_v = 8 / h, the packed width h·d_k is 8 for every h. */
export function packedWeights(source: WeightSource): { wq: Rows; wk: Rows; wv: Rows } {
  if (source === "lesson") return { wq: MULTI_HEAD_WEIGHTS.wq, wk: MULTI_HEAD_WEIGHTS.wk, wv: MULTI_HEAD_WEIGHTS.wv };
  const seed = source === "synthetic-a" ? 11 : 29;
  return {
    wq: syntheticMatrix(MODEL_WIDTH, MODEL_WIDTH, seed),
    wk: syntheticMatrix(MODEL_WIDTH, MODEL_WIDTH, seed + 1),
    wv: syntheticMatrix(MODEL_WIDTH, MODEL_WIDTH, seed + 2),
  };
}

/** Output projections W_O [8 × 8]. */
export type OutputSource = "identity" | "lesson" | "synthetic";

export const OUTPUT_SOURCES: readonly { value: OutputSource; label: string; description: string }[] = [
  { value: "identity", label: "Identity", description: "W^O = I: the output is the concatenation itself, so nothing is mixed." },
  { value: "lesson", label: "Sum and difference", description: "The lesson's W^O: output = [first half + second half | first half − second half] of the concatenation." },
  { value: "synthetic", label: "Synthetic", description: "Values from {−1, −½, 0, ½, 1} from a fixed seed (41). Not trained." },
];

export function outputWeights(source: OutputSource): Rows {
  if (source === "identity") return identity(MODEL_WIDTH);
  if (source === "lesson") return MULTI_HEAD_WEIGHTS.wo;
  return syntheticMatrix(MODEL_WIDTH, MODEL_WIDTH, 41);
}

// ── Explorer 2: projections and head splitting (d_model = 4, h = 2, d_k = 2) ────

export interface ProjectionPreset {
  id: string;
  label: string;
  description: string;
  x: Rows;
  wq: Rows;
  wk: Rows;
  wv: Rows;
}

const SMALL_X: Rows = [
  [1, 0, 2, 1],
  [0, 1, 1, 0],
  [2, 1, 0, 1],
];

export const PROJECTION_PRESETS: readonly ProjectionPreset[] = [
  {
    id: "halves",
    label: "Each head reads half",
    description: "Hand-made: head 1's columns copy x₀, x₁ and head 2's copy x₂, x₃ (keys and values are permuted), so each head sees a different half of every token.",
    x: SMALL_X,
    wq: identity(4),
    wk: [
      [0, 1, 0, 0],
      [1, 0, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ],
    wv: [
      [0, 0, 1, 0],
      [0, 0, 0, 1],
      [1, 0, 0, 0],
      [0, 1, 0, 0],
    ],
  },
  {
    id: "mixed",
    label: "Mixed weights",
    description: "Hand-made weights with negative entries: every head's columns read every coordinate, so each output column is a real dot product.",
    x: SMALL_X,
    wq: [
      [1, 0, 0, 1],
      [0, 1, -1, 0],
      [1, 1, 0, 0],
      [0, -1, 1, 1],
    ],
    wk: [
      [0, 1, 1, 0],
      [1, 0, 0, -1],
      [0, 1, 1, 1],
      [1, 0, -1, 0],
    ],
    wv: [
      [1, 0, 0, 1],
      [0, 1, 1, 0],
      [-1, 0, 1, 0],
      [0, 1, 0, -1],
    ],
  },
  {
    id: "synthetic",
    label: "Synthetic",
    description: "Values from a fixed seed (7): reproducible, not trained.",
    x: syntheticMatrix(3, 4, 5),
    wq: syntheticMatrix(4, 4, 7),
    wk: syntheticMatrix(4, 4, 8),
    wv: syntheticMatrix(4, 4, 9),
  },
];

// ── Explorer 5: concatenation and W_O (n = 3, d_model = 4, h = 2, d_v = 2) ──────

export interface OutputPreset {
  id: string;
  label: string;
  description: string;
  wo: Rows;
  bo: readonly number[];
}

export const OUTPUT_PRESETS: readonly OutputPreset[] = [
  { id: "identity", label: "Identity", description: "W^O = I: each output feature is one concatenated feature. Head 1 fills o₀, o₁ and head 2 fills o₂, o₃; nothing is mixed.", wo: identity(4), bo: [0, 0, 0, 0] },
  {
    id: "mix",
    label: "Sum and difference",
    description: "o₀, o₁ = head 1 + head 2 and o₂, o₃ = head 1 − head 2: every output feature mixes both heads, some with a negative sign.",
    wo: [
      [1, 0, 1, 0],
      [0, 1, 0, 1],
      [1, 0, -1, 0],
      [0, 1, 0, -1],
    ],
    bo: [0, 0, 0, 0],
  },
  {
    id: "bias",
    label: "Mixing with a bias",
    description: "The sum-and-difference W^O plus b_O = [0.5, 0, 0, −0.5]. A fully masked query's output is exactly b_O.",
    wo: [
      [1, 0, 1, 0],
      [0, 1, 0, 1],
      [1, 0, -1, 0],
      [0, 1, 0, -1],
    ],
    bo: [0.5, 0, 0, -0.5],
  },
];

/** The fixed inputs of explorer 5: the “Each head reads half” projections. */
export const OUTPUT_LAB_X: Rows = SMALL_X;
export const OUTPUT_LAB_WEIGHTS = (() => {
  const preset = PROJECTION_PRESETS[0] as ProjectionPreset;
  return { wq: preset.wq, wk: preset.wk, wv: preset.wv };
})();

// ── Explorer 4: longer sequences ────────────────────────────────────────────────

export interface ComparePreset {
  id: string;
  label: string;
  description: string;
  n: number;
  heads: number;
  source: WeightSource;
}

export const COMPARE_PRESETS: readonly ComparePreset[] = [
  { id: "lesson", label: "Lesson, 3 tokens", description: "The Learn lesson's worked example: two heads whose different patterns were built into the weights by hand.", n: 3, heads: 2, source: "lesson" },
  { id: "lesson-8", label: "Lesson weights, 8 tokens", description: "The same hand-made weights on all eight tokens.", n: 8, heads: 2, source: "lesson" },
  { id: "four-heads", label: "4 heads, 6 tokens", description: "Synthetic weights (seed 11) split into four heads of d_k = 2.", n: 6, heads: 4, source: "synthetic-a" },
  { id: "eight-tokens", label: "4 heads, 8 tokens", description: "Synthetic weights (seed 29) on the longest sequence, four heads of d_k = 2.", n: 8, heads: 4, source: "synthetic-b" },
];

/** Copies, so callers can never change the shared constants. */
export const sequence = (n: number): number[][] => copy(SEQUENCE_X.slice(0, n));
export const copyMatrix = copy;
