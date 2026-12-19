/**
 * Scaled dot-product attention on queries, keys and values that already exist:
 *
 *   Attention(Q, K, V) = softmax(Q·Kᵀ × scale + M) · V,   scale = 1/√d_k by default
 *
 * Softmax runs over each row, i.e. over the keys, so every query's weights sum to 1.
 * This function knows nothing about X or projection weights; selfAttention (self-attention.ts)
 * makes Q, K and V from X and then calls it.
 *
 * Fully masked rows (convention of this library): softmax of a row that is entirely −∞ is 0/0,
 * undefined. PyTorch's reference implementation would produce NaN there, and implementations that
 * use a large finite negative instead of −∞ produce uniform weights. Here such a row gets all-zero
 * weights and an all-zero output, and fullyMaskedRows[i] is true, so NaN never reaches the output.
 */
import type { Matrix } from "../embeddings/vector-math";
import { aggregateValues } from "./aggregation";
import { AttentionError } from "./errors";
import { applyAttentionMask, assertMask, combineMasks, createCausalMask, createPaddingMask, findFullyMaskedRows, maskToBias } from "./masks";
import { calculateAttentionScores, defaultAttentionScale, multiplyScores } from "./scores";
import { softmax } from "./softmax";
import type { AttentionMask, AttentionOptions, AttentionResult } from "./types";
import { assertEntries, assertMatrix, assertScale, assertSequenceLength } from "./validate";

// #region resolve-mask
/** The single mask the options describe, [n_q, n_k]: the AND of mask, causal and keyPadding; all true if none. */
export function resolveAttentionMask(options: AttentionOptions, queryCount: number, keyCount: number): boolean[][] {
  const masks: AttentionMask[] = [];
  if (options.mask !== undefined) {
    assertMask(options.mask, queryCount, keyCount);
    masks.push(options.mask);
  }
  if (options.causal === true) {
    if (queryCount !== keyCount) {
      throw new AttentionError("invalid-mask", `A causal mask needs as many queries as keys (${queryCount} and ${keyCount}).`);
    }
    masks.push(createCausalMask(queryCount));
  }
  if (options.keyPadding !== undefined) {
    if (options.keyPadding.length !== keyCount) {
      throw new AttentionError("invalid-mask", `The padding mask needs one entry per key (${keyCount}), not ${options.keyPadding.length}.`);
    }
    masks.push(createPaddingMask(options.keyPadding, queryCount));
  }
  if (masks.length === 0) return Array.from({ length: queryCount }, () => Array.from({ length: keyCount }, () => true));
  return combineMasks(...masks);
}
// #endregion

// #region masked-softmax
/**
 * Row softmax of masked scores, with fully masked rows handled explicitly: such a row gets
 * all-zero weights instead of the undefined 0/0.
 */
export function maskedSoftmaxRows(maskedScores: Matrix, allowed: AttentionMask): { weights: number[][]; fullyMaskedRows: boolean[] } {
  const fullyMaskedRows = findFullyMaskedRows(allowed);
  const weights = maskedScores.map((row, i) => (fullyMaskedRows[i] ? row.map(() => 0) : softmax(row)));
  return { weights, fullyMaskedRows };
}
// #endregion

// #region scaled-dot-product-attention
export function scaledDotProductAttention(query: Matrix, key: Matrix, value: Matrix, options: AttentionOptions = {}): AttentionResult {
  // Shapes first, before anything is computed: Q [n_q, d_k], K [n_k, d_k], V [n_k, d_v].
  const q = assertMatrix(query, "Q");
  const k = assertMatrix(key, "K");
  const v = assertMatrix(value, "V");
  assertSequenceLength(q.rows, "Q");
  assertSequenceLength(k.rows, "K");
  if (q.columns !== k.columns) {
    throw new AttentionError("shape-mismatch", `Queries and keys must have the same width d_k (${q.columns} and ${k.columns}).`);
  }
  if (v.rows !== k.rows) {
    throw new AttentionError("shape-mismatch", `V needs one row per key: ${k.rows} keys but ${v.rows} value rows.`);
  }
  assertEntries(q.rows, k.rows, "The score matrix");
  const scale = options.scale ?? defaultAttentionScale(q.columns);
  assertScale(scale);
  const allowed = resolveAttentionMask(options, q.rows, k.rows);

  const scores = calculateAttentionScores(query, key); // S = Q·Kᵀ          [n_q, n_k]
  const scaledScores = multiplyScores(scores, scale); //  S × scale          [n_q, n_k]
  const maskedScores = applyAttentionMask(scaledScores, allowed); // + M     [n_q, n_k]
  const { weights, fullyMaskedRows } = maskedSoftmaxRows(maskedScores, allowed); // A
  const output = aggregateValues(weights, value); //       O = A·V           [n_q, d_v]

  return {
    scores,
    scaledScores,
    allowed,
    bias: maskToBias(allowed),
    maskedScores,
    weights,
    output,
    fullyMaskedRows,
    scale,
    shape: { nQueries: q.rows, nKeys: k.rows, dK: q.columns, dV: v.columns },
  };
}
// #endregion
