/** Attention scores: every query compared with every key, then scaled. */
import type { Matrix } from "../embeddings/vector-math";
import { AttentionError } from "./errors";
import { matrixMultiply, transposeMatrix } from "./matrix";
import { assertDimension, assertEntries, assertMatrix, assertScale, assertSequenceLength } from "./validate";

// #region calculate-attention-scores
/**
 * S = Q·Kᵀ: S[i][j] = qᵢ · kⱼ, how well query i matches key j.
 * [n_q, d_k] · [d_k, n_k] → [n_q, n_k]. Scores are any real numbers, not probabilities.
 */
export function calculateAttentionScores(query: Matrix, key: Matrix): number[][] {
  const q = assertMatrix(query, "Q");
  const k = assertMatrix(key, "K");
  assertSequenceLength(q.rows, "Q");
  assertSequenceLength(k.rows, "K");
  if (q.columns !== k.columns) {
    throw new AttentionError("shape-mismatch", `Queries and keys must have the same width d_k (${q.columns} and ${k.columns}).`);
  }
  assertEntries(q.rows, k.rows, "The score matrix");
  return matrixMultiply(query, transposeMatrix(key));
}
// #endregion

// #region multiply-scores
/** Every score times `factor`. Throws if a product overflows to infinity. */
export function multiplyScores(scores: Matrix, factor: number): number[][] {
  assertMatrix(scores, "The scores");
  assertScale(factor);
  const scaled = scores.map((row) => row.map((score) => score * factor));
  assertMatrix(scaled, "The scaled scores");
  return scaled;
}
// #endregion

// #region default-attention-scale
/** The standard multiplier 1/√d_k. */
export function defaultAttentionScale(keyDimension: number): number {
  assertDimension(keyDimension, "d_k");
  return 1 / Math.sqrt(keyDimension);
}
// #endregion

// #region scale-attention-scores
/**
 * S / √d_k, computed as S × (1/√d_k): the same single code path as an explicit
 * `scale: 1/√d_k`, so both give bit-for-bit identical results.
 */
export function scaleAttentionScores(scores: Matrix, keyDimension: number): number[][] {
  return multiplyScores(scores, defaultAttentionScale(keyDimension));
}
// #endregion
