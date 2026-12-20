/**
 * Inputs for the Transformer Blocks Lab. Hand-made values (the lesson's worked example) or
 * SYNTHETIC values from fixed seeds (reproducible, never trained). Every output is computed by
 * lib/transformer and lib/attention.
 */
import type { MultiHeadWeights } from "../../../lib/attention/multi-head";
import type { FeedForwardWeights, SwiGluWeights } from "../../../lib/transformer/layers";
import { BLOCK_ATTENTION, BLOCK_FFN, BLOCK_SWIGLU, BLOCK_X } from "../../transformer-blocks/example-data";
import { syntheticMatrix } from "../multi-head-attention/presets";

type Rows = readonly (readonly number[])[];
export const copyRows = (rows: Rows): number[][] => rows.map((row) => [...row]);

export const LAB_D_MODEL = 4;
export const LAB_HEADS = 2;
export const MAX_LAB_TOKENS = 4;

/** Four token rows; the first two are the lesson's worked example. */
export const LAB_X: Rows = [...BLOCK_X, [0.5, -1, 1.5, 2], [-1, 1, 0, 3]];

export type WeightSet = "lesson" | "synthetic";
export const WEIGHT_SETS: readonly { value: WeightSet; label: string; description: string }[] = [
  { value: "lesson", label: "Lesson weights", description: "The lesson's hand-made weights: attention with W_O = ½·I, an FFN that returns ½·x with ReLU, SwiGLU with identity gate and up." },
  { value: "synthetic", label: "Synthetic", description: "Values from {−1, −½, 0, ½, 1} generated from fixed seeds (61–67). Reproducible, not trained." },
];

const scaled = (rows: number[][], factor: number) => rows.map((row) => row.map((v) => v * factor));

export function attentionWeights(set: WeightSet): MultiHeadWeights {
  if (set === "lesson") return BLOCK_ATTENTION;
  return { wq: syntheticMatrix(4, 4, 61), wk: syntheticMatrix(4, 4, 62), wv: syntheticMatrix(4, 4, 63), wo: scaled(syntheticMatrix(4, 4, 64), 0.5) };
}

export function ffnWeights(set: WeightSet): FeedForwardWeights {
  if (set === "lesson") return BLOCK_FFN;
  return { w1: syntheticMatrix(4, 8, 65), w2: scaled(syntheticMatrix(8, 4, 66), 0.5) };
}

export function swiGluWeights(set: WeightSet): SwiGluWeights {
  if (set === "lesson") return BLOCK_SWIGLU;
  return { wGate: syntheticMatrix(4, 8, 67), wUp: syntheticMatrix(4, 8, 68), wDown: scaled(syntheticMatrix(8, 4, 69), 0.5) };
}

/** Activation inputs: a spread of values where the four activations differ. */
export const ACTIVATION_PRESETS = [
  { id: "spread", label: "Spread", description: "From −3 to 3: where ReLU, GELU and SiLU agree and where they differ.", values: [-3, -1.5, -0.75, 0, 0.5, 1, 2, 3] },
  { id: "negative", label: "Negative region", description: "Negative inputs: ReLU gives 0, GELU and SiLU dip slightly below 0.", values: [-4, -2, -1.5, -1.28, -1, -0.75, -0.5, -0.25] },
  { id: "large", label: "Large magnitudes", description: "For large |x| all three behave like ReLU: x or 0.", values: [-8, -6, -4, 4, 6, 8, 9.5, -9.5] },
] as const;

/** Normalisation inputs: one token row, its learned γ and β. */
export const NORM_PRESETS = [
  { id: "lesson", label: "Lesson t₀", description: "The lesson's token t₀ = [1, 2, 3, 4], γ = 1, β = 0.", x: [1, 2, 3, 4], gamma: [1, 1, 1, 1], beta: [0, 0, 0, 0] },
  { id: "offset", label: "Shifted by 100", description: "[101, 102, 103, 104]: LayerNorm gives the same output as [1, 2, 3, 4]; RMSNorm does not.", x: [101, 102, 103, 104], gamma: [1, 1, 1, 1], beta: [0, 0, 0, 0] },
  { id: "constant", label: "Constant row", description: "[5, 5, 5, 5]: σ² = 0, so ε alone keeps the division finite and LayerNorm returns zeros.", x: [5, 5, 5, 5], gamma: [1, 1, 1, 1], beta: [0, 0, 0, 0] },
  { id: "affine", label: "Learned γ and β", description: "γ = [1, 2, 1, 0.5], β = [0, 0, 1, 0]: the layer re-scales and shifts each feature after normalising.", x: [1, 2, 3, 4], gamma: [1, 2, 1, 0.5], beta: [0, 0, 1, 0] },
] as const;
