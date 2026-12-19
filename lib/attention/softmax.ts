/**
 * Numerically stable softmax. softmax(x)ᵢ = exp(xᵢ) / Σⱼ exp(xⱼ), computed as
 * exp(xᵢ − max) / Σⱼ exp(xⱼ − max): subtracting the largest value changes nothing mathematically,
 * but keeps every exponent ≤ 0, so exp never overflows and the largest term is exactly 1.
 *
 * −∞ marks a masked entry: exp(−∞) = 0, so it gets weight 0. NaN and +∞ are rejected. A row
 * whose entries are ALL −∞ is rejected too: its softmax is 0/0, undefined. The attention
 * functions detect fully masked rows themselves before calling softmax (see scaled-dot-product.ts).
 */
import type { Matrix, Vector } from "../embeddings/vector-math";
import { AttentionError } from "./errors";
import { assertMatrixShape } from "./validate";

export interface SoftmaxWorking {
  /** The largest finite input. */
  max: number;
  /** x − max: every value ≤ 0 (−∞ stays −∞). */
  shifted: number[];
  /** exp(x − max): every value in [0, 1], the largest exactly 1. */
  exponentials: number[];
  /** Σ exp(x − max): at least 1. */
  total: number;
  /** exp(x − max) / total: non-negative, summing to 1. */
  weights: number[];
}

// #region softmax-working
/** Softmax with every intermediate value, for display. */
export function softmaxWorking(values: Vector): SoftmaxWorking {
  if (values.length === 0) throw new AttentionError("empty-vector", "Softmax needs at least one value.");
  let max = -Infinity;
  for (const value of values) {
    if (Number.isNaN(value) || value === Infinity) {
      throw new AttentionError("non-finite", "Softmax accepts finite numbers and −∞ (a masked entry), not NaN or +∞.");
    }
    if (value > max) max = value;
  }
  if (max === -Infinity) {
    throw new AttentionError("fully-masked", "Every value is −∞, so softmax is undefined (0 divided by 0).");
  }
  const shifted = values.map((value) => value - max);
  const exponentials = shifted.map((value) => Math.exp(value));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return { max, shifted, exponentials, total, weights: exponentials.map((value) => value / total) };
}
// #endregion

// #region softmax
/** Turns any scores into non-negative weights that sum to 1. Larger scores get larger weights. */
export function softmax(values: Vector): number[] {
  return softmaxWorking(values).weights;
}
// #endregion

// #region softmax-rows
/** Softmax of each row separately: in attention, each query's scores are normalised over the keys. */
export function softmaxRows(matrix: Matrix): number[][] {
  assertMatrixShape(matrix, "The score matrix");
  return matrix.map((row) => softmax(row));
}
// #endregion
