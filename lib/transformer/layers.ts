/**
 * The non-attention layers of a Transformer block, each applied to every token row independently:
 * feed-forward networks (standard and SwiGLU), residual addition, LayerNorm, RMSNorm and dropout.
 *
 *   FFN(x)    = act(x·W₁ + b₁) · W₂ + b₂                    [n, d_model] → [n, d_ff] → [n, d_model]
 *   SwiGLU(x) = (SiLU(x·W_gate) ⊙ (x·W_up)) · W_down        the convention of LLaMA (w1 = gate, w3 = up, w2 = down)
 *   LayerNorm(x) = (x − μ) / √(σ² + ε) · γ + β             μ, σ² over the d_model features of ONE token
 *   RMSNorm(x)   = x / √(mean(x²) + ε) · γ                  no mean subtraction, no β
 *
 * Normalisation is per token: each row is normalised over its own features; tokens never share
 * statistics (unlike batch normalisation). Variance is the biased one (divide by d), as in PyTorch.
 * References: Ba et al., “Layer Normalization” (2016); Zhang & Sennrich, “Root Mean Square Layer
 * Normalization” (2019); Shazeer, “GLU Variants Improve Transformer” (2020).
 */
import type { Matrix, Vector } from "../embeddings/vector-math";
import { AttentionError } from "../attention/errors";
import { linearProjection } from "../attention/projection";
import { assertDimension, assertMatrix, assertVector } from "../attention/validate";
import { applyActivation, silu, type ActivationName } from "./activations";

function assertShape(matrix: Matrix, name: string, rows: number, columns: number): void {
  const s = assertMatrix(matrix, name);
  if (s.rows !== rows || s.columns !== columns) {
    throw new AttentionError("shape-mismatch", `${name} must be ${rows} × ${columns}, not ${s.rows} × ${s.columns}.`);
  }
}

function assertLength(vector: Vector | undefined, name: string, length: number): void {
  if (vector === undefined) return;
  assertVector(vector, name);
  if (vector.length !== length) throw new AttentionError("shape-mismatch", `${name} must have ${length} values, not ${vector.length}.`);
}

// #region ffn-types
/** A standard two-layer feed-forward network. W₁ [d_model, d_ff], W₂ [d_ff, d_model]. */
export interface FeedForwardWeights {
  w1: Matrix;
  b1?: Vector;
  w2: Matrix;
  b2?: Vector;
}

/** A SwiGLU feed-forward network (no biases, as in LLaMA). W_gate, W_up [d_model, d_ff], W_down [d_ff, d_model]. */
export interface SwiGluWeights {
  wGate: Matrix;
  wUp: Matrix;
  wDown: Matrix;
}

export interface FeedForwardResult {
  /** x·W₁ + b₁ (standard) or x·W_gate (SwiGLU), [n, d_ff]: before the nonlinearity. */
  hidden: number[][];
  /** act(hidden) (standard) or SiLU(gate) (SwiGLU), [n, d_ff]. */
  activated: number[][];
  /** SwiGLU only: x·W_up, [n, d_ff]. */
  up: number[][] | null;
  /** SwiGLU only: SiLU(gate) ⊙ up, [n, d_ff]. */
  gated: number[][] | null;
  /** The FFN output, [n, d_model]. */
  output: number[][];
}
// #endregion

// #region feed-forward
/** act(x·W₁ + b₁)·W₂ + b₂, the same small network applied to every token row. */
export function feedForward(input: Matrix, weights: FeedForwardWeights, activation: ActivationName): FeedForwardResult {
  const x = assertMatrix(input, "The FFN input");
  const w1 = assertMatrix(weights.w1, "W₁");
  assertDimension(w1.columns, "d_ff");
  if (w1.rows !== x.columns) throw new AttentionError("shape-mismatch", `W₁ needs one row per input feature (${x.columns}), not ${w1.rows}.`);
  assertShape(weights.w2, "W₂", w1.columns, x.columns);
  assertLength(weights.b1, "b₁", w1.columns);
  assertLength(weights.b2, "b₂", x.columns);

  const hidden = linearProjection(input, weights.w1, weights.b1); //   [n, d_ff]   expand
  const activated = applyActivation(hidden, activation); //             [n, d_ff]   nonlinearity
  const output = linearProjection(activated, weights.w2, weights.b2); // [n, d_model] project back
  return { hidden, activated, up: null, gated: null, output };
}
// #endregion

// #region swiglu
/** (SiLU(x·W_gate) ⊙ (x·W_up))·W_down: the gate decides, feature by feature, how much of “up” passes. */
export function swiGlu(input: Matrix, weights: SwiGluWeights): FeedForwardResult {
  const x = assertMatrix(input, "The FFN input");
  const gate = assertMatrix(weights.wGate, "W_gate");
  assertDimension(gate.columns, "d_ff");
  if (gate.rows !== x.columns) throw new AttentionError("shape-mismatch", `W_gate needs one row per input feature (${x.columns}), not ${gate.rows}.`);
  assertShape(weights.wUp, "W_up", x.columns, gate.columns);
  assertShape(weights.wDown, "W_down", gate.columns, x.columns);

  const hidden = linearProjection(input, weights.wGate); //                 [n, d_ff]
  const activated = hidden.map((row) => row.map((value) => silu(value))); // SiLU(gate)
  const up = linearProjection(input, weights.wUp); //                       [n, d_ff]
  const gated = activated.map((row, i) => row.map((value, j) => value * (up[i]?.[j] ?? 0))); // element-wise ⊙
  const output = linearProjection(gated, weights.wDown); //                 [n, d_model]
  return { hidden, activated, up, gated, output };
}
// #endregion

// #region add-residual
/** x + f(x): a sub-layer's output added back onto its input, element by element. Shapes must match. */
export function addResidual(input: Matrix, update: Matrix): number[][] {
  const a = assertMatrix(input, "The residual input");
  const b = assertMatrix(update, "The sub-layer output");
  if (a.rows !== b.rows || a.columns !== b.columns) {
    throw new AttentionError("shape-mismatch", `A residual connection adds matrices of the same shape: ${a.rows} × ${a.columns} and ${b.rows} × ${b.columns}.`);
  }
  return input.map((row, i) => row.map((value, j) => value + (update[i]?.[j] ?? 0)));
}
// #endregion

// #region norm-types
export interface LayerNormParams {
  /** γ [d_model], default all 1. */
  gamma?: Vector;
  /** β [d_model], default all 0. */
  beta?: Vector;
  /** Added to the variance before the square root. Default 1e-5 (PyTorch). */
  epsilon?: number;
}

export interface RmsNormParams {
  /** γ [d_model], default all 1. */
  gamma?: Vector;
  /** Default 1e-6 (LLaMA). */
  epsilon?: number;
}

export interface NormResult {
  output: number[][];
  /** Per token: μ (LayerNorm) or 0 (RMSNorm, which does not centre). */
  means: number[];
  /** Per token: σ² (LayerNorm) or mean(x²) (RMSNorm). */
  variances: number[];
  /** Per token: the divisor √(σ² + ε) or √(mean(x²) + ε). */
  scales: number[];
  epsilon: number;
}
// #endregion

export const LAYER_NORM_EPSILON = 1e-5;
export const RMS_NORM_EPSILON = 1e-6;

function assertEpsilon(epsilon: number): void {
  if (!Number.isFinite(epsilon) || epsilon <= 0) {
    throw new AttentionError("invalid-scale", `ε keeps the division safe and must be a finite number above 0, not ${epsilon}.`);
  }
}

// #region layer-norm
/** Each token row: subtract its mean, divide by its standard deviation (with ε), then scale by γ and shift by β. */
export function layerNorm(input: Matrix, params: LayerNormParams = {}): NormResult {
  const x = assertMatrix(input, "The LayerNorm input");
  const epsilon = params.epsilon ?? LAYER_NORM_EPSILON;
  assertEpsilon(epsilon);
  assertLength(params.gamma, "γ", x.columns);
  assertLength(params.beta, "β", x.columns);
  const d = x.columns;
  const means = input.map((row) => row.reduce((sum, v) => sum + v, 0) / d); //                   μ per token
  const variances = input.map((row, i) => row.reduce((sum, v) => sum + (v - (means[i] ?? 0)) ** 2, 0) / d); // σ² per token
  const scales = variances.map((variance) => Math.sqrt(variance + epsilon));
  const output = input.map((row, i) =>
    row.map((v, j) => ((v - (means[i] ?? 0)) / (scales[i] ?? 1)) * (params.gamma?.[j] ?? 1) + (params.beta?.[j] ?? 0)),
  );
  return { output, means, variances, scales, epsilon };
}
// #endregion

// #region rms-norm
/** Each token row divided by its root mean square (with ε), then scaled by γ. No centring, no β. */
export function rmsNorm(input: Matrix, params: RmsNormParams = {}): NormResult {
  const x = assertMatrix(input, "The RMSNorm input");
  const epsilon = params.epsilon ?? RMS_NORM_EPSILON;
  assertEpsilon(epsilon);
  assertLength(params.gamma, "γ", x.columns);
  const d = x.columns;
  const variances = input.map((row) => row.reduce((sum, v) => sum + v * v, 0) / d); // mean(x²) per token
  const scales = variances.map((meanSquare) => Math.sqrt(meanSquare + epsilon));
  const output = input.map((row, i) => row.map((v, j) => (v / (scales[i] ?? 1)) * (params.gamma?.[j] ?? 1)));
  return { output, means: input.map(() => 0), variances, scales, epsilon };
}
// #endregion

// #region dropout
/**
 * Inverted dropout. At inference (training = false) it is the identity: nothing is dropped and
 * nothing is rescaled. In training each value is kept with probability 1 − p and divided by 1 − p,
 * so the expected value is unchanged. `keep` decides which entries survive (a seeded mask in the
 * lab, random in real training).
 */
export function dropout(input: Matrix, rate: number, training: boolean, keep: (row: number, column: number) => boolean): number[][] {
  assertMatrix(input, "The dropout input");
  if (!Number.isFinite(rate) || rate < 0 || rate >= 1) throw new AttentionError("invalid-scale", `The dropout rate must be in [0, 1), not ${rate}.`);
  if (!training || rate === 0) return input.map((row) => [...row]);
  return input.map((row, i) => row.map((v, j) => (keep(i, j) ? v / (1 - rate) : 0)));
}
// #endregion
