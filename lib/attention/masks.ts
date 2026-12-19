/**
 * Attention masks. Convention of this library: `true` = this query MAY attend to this key,
 * `false` = blocked. (PyTorch's scaled_dot_product_attention uses the same meaning for a boolean
 * attn_mask; nn.MultiheadAttention uses the opposite, where True means "not allowed".)
 *
 * A mask enters the formula as an additive matrix M: 0 where allowed, −∞ where blocked, so
 * softmax(S × scale + M) gives blocked keys exactly zero weight.
 */
import type { Matrix } from "../embeddings/vector-math";
import { AttentionError } from "./errors";
import type { AttentionMask, KeyPaddingMask } from "./types";
import { assertMatrix, assertSequenceLength } from "./validate";

/** A boolean mask of exactly `rows` × `columns`. */
export function assertMask(mask: AttentionMask, rows: number, columns: number, name = "The mask"): void {
  if (mask.length !== rows || mask.some((row) => row.length !== columns)) {
    throw new AttentionError("invalid-mask", `${name} must have ${rows} rows of ${columns} entries (one row per query, one entry per key).`);
  }
  if (!mask.every((row) => row.every((entry) => typeof entry === "boolean"))) {
    throw new AttentionError("invalid-mask", `${name} may contain only true (may attend) and false (blocked).`);
  }
}

// #region create-causal-mask
/**
 * The causal mask for n positions: query i may attend to keys 0…i (itself and earlier), never to
 * later keys. allowed[i][j] = j ≤ i: a lower-triangular pattern including the diagonal.
 */
export function createCausalMask(sequenceLength: number): boolean[][] {
  assertSequenceLength(sequenceLength);
  return Array.from({ length: sequenceLength }, (_, i) => Array.from({ length: sequenceLength }, (_, j) => j <= i));
}
// #endregion

// #region create-padding-mask
/**
 * A key padding mask repeated for every query: allowed[i][j] = keyPadding[j]. Padding keys are
 * blocked for every query. Padded queries still get a row; their outputs are ignored downstream.
 */
export function createPaddingMask(keyPadding: KeyPaddingMask, queryCount: number): boolean[][] {
  assertSequenceLength(keyPadding.length, "The padding mask");
  assertSequenceLength(queryCount, "The number of queries");
  if (!keyPadding.every((entry) => typeof entry === "boolean")) {
    throw new AttentionError("invalid-mask", "The padding mask may contain only true (real token) and false (padding).");
  }
  return Array.from({ length: queryCount }, () => [...keyPadding]);
}
// #endregion

// #region combine-masks
/** Several masks of the same shape, combined: a key is allowed only if every mask allows it. */
export function combineMasks(...masks: AttentionMask[]): boolean[][] {
  const [first, ...rest] = masks;
  if (!first) throw new AttentionError("invalid-mask", "Give at least one mask to combine.");
  const rows = first.length;
  const columns = first[0]?.length ?? 0;
  if (rows === 0 || columns === 0) throw new AttentionError("invalid-mask", "A mask needs at least one row and one column.");
  for (const mask of masks) assertMask(mask, rows, columns);
  return first.map((row, i) => row.map((entry, j) => entry && rest.every((mask) => mask[i]?.[j] === true)));
}
// #endregion

// #region mask-to-bias
/** The additive form M of a mask: 0 where allowed, −∞ where blocked. */
export function maskToBias(allowed: AttentionMask): number[][] {
  return allowed.map((row) => row.map((entry) => (entry ? 0 : -Infinity)));
}
// #endregion

// #region apply-attention-mask
/**
 * S + M: allowed scores unchanged, blocked scores −∞. Applied BEFORE softmax, so blocked keys get
 * weight exp(−∞) = 0. Scores must be finite: the only −∞ values are the ones the mask puts in.
 */
export function applyAttentionMask(scores: Matrix, allowed: AttentionMask): number[][] {
  const { rows, columns } = assertMatrix(scores, "The scores");
  assertMask(allowed, rows, columns);
  return scores.map((row, i) => row.map((score, j) => (allowed[i]?.[j] ? score : -Infinity)));
}
// #endregion

// #region fully-masked-rows
/** fullyMasked[i] is true when query i may attend to no key at all. */
export function findFullyMaskedRows(allowed: AttentionMask): boolean[] {
  return allowed.map((row) => !row.some((entry) => entry));
}
// #endregion
