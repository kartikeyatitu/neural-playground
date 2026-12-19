/**
 * Presets for the Self-Attention Lab. Every input here is a small hand-made ILLUSTRATIVE value,
 * not a trained parameter. Anything derived from them (Q, K, scores) is computed with lib/attention
 * when this module loads, never typed by hand.
 */
import { createQueryKeyValue } from "../../../lib/attention/projection";
import { calculateAttentionScores } from "../../../lib/attention/scores";
import { EXAMPLE_WEIGHTS, EXAMPLE_WK, EXAMPLE_WQ, EXAMPLE_WV, EXAMPLE_X } from "../../self-attention/example-data";

type Rows = readonly (readonly number[])[];
const copy = (rows: Rows): number[][] => rows.map((row) => [...row]);

/**
 * Eight hand-made input rows (d_model = 3) for the masking and pipeline explorers. The first three
 * are the lesson's worked example, so a three-token sequence reproduces the lesson's numbers.
 */
export const SEQUENCE_X: Rows = [
  ...EXAMPLE_X,
  [0, 1, 1],
  [2, 0, 0],
  [1, 0, -1],
  [0, 1, 0],
  [1, 2, 1],
];
/** The lesson's projections: d_model = 3 → d_k = 4 (even, so RoPE applies), d_v = 2. */
export const SEQUENCE_WEIGHTS = EXAMPLE_WEIGHTS;

/** A hand-made learned position table for 8 positions (d_model = 3): illustrative, not trained. */
export const LEARNED_TABLE: Rows = [
  [0.1, 0, -0.1],
  [0, 0.2, 0.1],
  [-0.1, 0.1, 0.2],
  [0.2, -0.1, 0],
  [0.1, 0.1, -0.2],
  [-0.2, 0, 0.1],
  [0, -0.2, 0.2],
  [0.2, 0.2, 0],
];

// ── Explorer 1: projections ───────────────────────────────────────────────────
export interface ProjectionPreset {
  id: string;
  label: string;
  description: string;
  x: Rows;
  wq: Rows;
  wk: Rows;
  wv: Rows;
}

const I3 = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];

export const PROJECTION_PRESETS: readonly ProjectionPreset[] = [
  {
    id: "lesson",
    label: "Lesson example",
    description: "The worked example from the lesson: d_model = 3, dₖ = 4, dᵥ = 2.",
    x: EXAMPLE_X,
    wq: EXAMPLE_WQ,
    wk: EXAMPLE_WK,
    wv: EXAMPLE_WV,
  },
  {
    id: "same-query-key",
    label: "Wq = Wk",
    description: "Queries and keys share one matrix, so S = QKᵀ comes out symmetric.",
    x: EXAMPLE_X,
    wq: EXAMPLE_WQ,
    wk: EXAMPLE_WQ,
    wv: EXAMPLE_WV,
  },
  {
    id: "identity",
    label: "Identity projections",
    description: "Every W is the identity, so Q = K = V = X: attention without learned projections.",
    x: EXAMPLE_X,
    wq: I3,
    wk: I3,
    wv: I3,
  },
  {
    id: "wide-values",
    label: "dᵥ wider than dₖ",
    description: "Queries and keys have 2 numbers, values 4: the widths are independent.",
    x: EXAMPLE_X,
    wq: [
      [1, 0],
      [0, 1],
      [1, -1],
    ],
    wk: [
      [0, 1],
      [1, 0],
      [-1, 1],
    ],
    wv: [
      [1, 0, 0, 1],
      [0, 1, 0, 1],
      [0, 0, 1, -1],
    ],
  },
];

// ── Explorer 2: scores ────────────────────────────────────────────────────────
export interface ScoresPreset {
  id: string;
  label: string;
  description: string;
  query: Rows;
  key: Rows;
}

const lessonQkv = createQueryKeyValue(EXAMPLE_X, EXAMPLE_WEIGHTS);

export const SCORES_PRESETS: readonly ScoresPreset[] = [
  { id: "lesson", label: "Lesson example", description: "Q and K of the worked example, computed from X, Wq and Wk.", query: lessonQkv.query, key: lessonQkv.key },
  {
    id: "keys-equal-queries",
    label: "K = Q",
    description: "When keys equal queries, S = QQᵀ is symmetric. With separate projections it usually is not.",
    query: lessonQkv.query,
    key: lessonQkv.query,
  },
  {
    id: "opposite",
    label: "Opposite directions",
    description: "Keys pointing away from a query give negative scores: scores are not probabilities.",
    query: [
      [1, 1],
      [1, -1],
    ],
    key: [
      [1, 1],
      [-1, -1],
      [1, -1],
    ],
  },
  {
    id: "cross-shape",
    label: "2 queries, 4 keys",
    description: "Queries and keys need the same width, not the same count: S is 2 × 4 (the shape of cross-attention).",
    query: [
      [1, 0, 1],
      [0, 2, -1],
    ],
    key: [
      [1, 1, 0],
      [0, 1, 1],
      [2, 0, 0],
      [-1, 0, 1],
    ],
  },
];

// ── Explorer 3: scaling and softmax ───────────────────────────────────────────
export interface SoftmaxPreset {
  id: string;
  label: string;
  description: string;
  scores: Rows;
  dK: number;
}

export const SOFTMAX_PRESETS: readonly SoftmaxPreset[] = [
  {
    id: "lesson",
    label: "Lesson scores",
    description: "S = QKᵀ from the worked example, dₖ = 4.",
    scores: calculateAttentionScores(lessonQkv.query, lessonQkv.key),
    dK: 4,
  },
  {
    id: "equal",
    label: "Equal scores",
    description: "Equal scores give equal weights, whatever the scale.",
    scores: [
      [2, 2, 2],
      [0, 0, 0],
    ],
    dK: 4,
  },
  {
    id: "large",
    label: "Very large scores",
    description: "exp(1000) overflows to ∞; subtracting the maximum first keeps every value finite.",
    scores: [
      [1000, 999, 998],
      [1200, 1000, 1100],
    ],
    dK: 1,
  },
  {
    id: "wide-dk",
    label: "dₖ = 64",
    description: "Raw scores of 64-wide vectors are large; dividing by √64 = 8 keeps softmax from saturating.",
    scores: [
      [12, 4, -8],
      [-3, 9, 6],
    ],
    dK: 64,
  },
];

// ── Explorer 4: heatmap and weighted output ───────────────────────────────────
export interface ValuesPreset {
  id: string;
  label: string;
  description: string;
  value: Rows;
}

export const VALUES_PRESETS: readonly ValuesPreset[] = [
  { id: "lesson", label: "Lesson values", description: "V of the worked example (dᵥ = 2).", value: lessonQkv.value },
  {
    id: "one-hot",
    label: "One-hot values",
    description: "Each value marks its own token, so every output row equals that query's weights.",
    value: copy(I3),
  },
  {
    id: "constant",
    label: "Identical values",
    description: "When every value is the same, every output is that value, whatever the weights.",
    value: [
      [2, -1],
      [2, -1],
      [2, -1],
    ],
  },
];
/** Queries and keys for the heatmap explorer: the lesson's, so its weights match the lesson. */
export const HEATMAP_QUERY: Rows = lessonQkv.query;
export const HEATMAP_KEY: Rows = lessonQkv.key;

// ── Explorer 5: masks ─────────────────────────────────────────────────────────
export interface MaskPreset {
  id: string;
  label: string;
  description: string;
  n: number;
  causal: boolean;
  /** true = real token, false = padding (the library's convention). */
  padding: readonly boolean[];
}

export const MASK_PRESETS: readonly MaskPreset[] = [
  { id: "unmasked", label: "Unmasked (encoder)", description: "Every query may attend to every key.", n: 4, causal: false, padding: [true, true, true, true] },
  { id: "causal", label: "Causal (decoder)", description: "Each query sees itself and earlier positions only.", n: 6, causal: true, padding: [true, true, true, true, true, true] },
  {
    id: "padded",
    label: "Right padding",
    description: "The last two positions are padding: no query may take information from them.",
    n: 5,
    causal: false,
    padding: [true, true, true, false, false],
  },
  {
    id: "left-padded-causal",
    label: "Left padding + causal",
    description: "Query 0 may only see key 0 (causal), and key 0 is padding: a fully masked row.",
    n: 4,
    causal: true,
    padding: [false, true, true, true],
  },
];

// ── Explorer 6: pipeline ──────────────────────────────────────────────────────
export type PipelinePosition = "none" | "learned" | "sinusoidal" | "rope";

export interface PipelinePreset {
  id: string;
  label: string;
  description: string;
  n: number;
  position: PipelinePosition;
  causal: boolean;
  padding: readonly boolean[];
}

export const PIPELINE_PRESETS: readonly PipelinePreset[] = [
  { id: "lesson", label: "Lesson example", description: "Three tokens, no position, no mask: the lesson's numbers.", n: 3, position: "none", causal: false, padding: [true, true, true] },
  { id: "rope-causal", label: "Decoder with RoPE", description: "Causal mask, RoPE on queries and keys.", n: 5, position: "rope", causal: true, padding: [true, true, true, true, true] },
  {
    id: "sinusoidal-padded",
    label: "Sinusoidal, padded",
    description: "Sinusoidal vectors added to X; the last position is padding.",
    n: 5,
    position: "sinusoidal",
    causal: false,
    padding: [true, true, true, true, false],
  },
  { id: "learned-causal", label: "Learned positions", description: "A learned table added to X, with a causal mask.", n: 4, position: "learned", causal: true, padding: [true, true, true, true] },
];
