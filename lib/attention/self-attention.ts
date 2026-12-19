/**
 * Self-attention: queries, keys and values are all projections of the SAME input rows X.
 *
 *   Q = X·Wq,  K = X·Wk,  V = X·Wv,  output = Attention(Q, K, V)
 *
 * Compare scaledDotProductAttention, which takes Q, K and V as given (they could come from
 * different sequences, as in cross-attention).
 *
 * Position information is applied in exactly one place, chosen by a single PositionOption:
 * learned and sinusoidal vectors are added to the embeddings BEFORE the projections
 * (addPositions); RoPE rotates Q and K AFTER them (applyRotaryPositions). Each function does
 * nothing for the other methods, so a position can never be applied twice. Multi-head attention
 * reuses both: addPositions once on X, applyRotaryPositions on each head's Q and K.
 */
import type { Matrix } from "../embeddings/vector-math";
import { applyRoPE } from "../positional/rope";
import { createPositionalEncodingMatrix } from "../positional/sinusoidal";
import { addPositionalEncodings } from "../positional/vectors";
import { AttentionError } from "./errors";
import { createQueryKeyValue } from "./projection";
import { scaledDotProductAttention } from "./scaled-dot-product";
import type { AttentionOptions, PositionedSelfAttentionResult, PositionOption, ProjectionWeights, SelfAttentionResult } from "./types";
import { assertMatrix, assertSequenceLength } from "./validate";

const copyRows = (matrix: Matrix): number[][] => matrix.map((row) => [...row]);

function assertFrequencyBase(base: number | undefined): void {
  if (base !== undefined && (!Number.isFinite(base) || base <= 1)) {
    throw new AttentionError("invalid-position", `The frequency base must be a finite number above 1, not ${base}.`);
  }
}

// #region self-attention
/** Self-attention on input rows X [n, d_model] with one head's projection weights. Output [n, d_v]. */
export function selfAttention(input: Matrix, weights: ProjectionWeights, options: AttentionOptions = {}): SelfAttentionResult {
  const qkv = createQueryKeyValue(input, weights);
  return { ...scaledDotProductAttention(qkv.query, qkv.key, qkv.value, options), ...qkv, input: copyRows(input) };
}
// #endregion

// #region add-positions
/**
 * X = E + P for learned and sinusoidal positions (position p's vector added to row p).
 * For "none" and "rope", X = E: nothing is added to the input.
 */
export function addPositions(embeddings: Matrix, position: PositionOption): { input: number[][]; positions: number[][] | null } {
  const e = assertMatrix(embeddings, "The embeddings");
  assertSequenceLength(e.rows, "The embeddings");
  let positions: number[][] | null = null;
  if (position.method === "sinusoidal") {
    assertFrequencyBase(position.base);
    positions = createPositionalEncodingMatrix(e.rows, e.columns, position.base);
  } else if (position.method === "learned") {
    const table = assertMatrix(position.table, "The learned position table");
    if (table.rows < e.rows) {
      throw new AttentionError("too-long", `The learned table has rows for ${table.rows} positions, but the sequence has ${e.rows}.`);
    }
    if (table.columns !== e.columns) {
      throw new AttentionError("shape-mismatch", `Position vectors must be as wide as the embeddings (${e.columns}), not ${table.columns}.`);
    }
    positions = copyRows(position.table.slice(0, e.rows));
  }
  return { input: positions ? addPositionalEncodings(embeddings, positions) : copyRows(embeddings), positions };
}
// #endregion

// #region apply-rotary-positions
/**
 * For RoPE: query row i and key row j rotated for positions i and j, so their scores depend on
 * the offset j − i. Needs an even width (rotations act on pairs). For every other method: null.
 */
export function applyRotaryPositions(query: Matrix, key: Matrix, position: PositionOption): { query: number[][]; key: number[][] } | null {
  if (position.method !== "rope") return null;
  const q = assertMatrix(query, "Q");
  const k = assertMatrix(key, "K");
  if (q.columns !== k.columns) {
    throw new AttentionError("shape-mismatch", `Queries and keys must have the same width d_k (${q.columns} and ${k.columns}).`);
  }
  if (q.columns % 2 !== 0) {
    throw new AttentionError("invalid-dimension", `RoPE rotates pairs of coordinates, so d_k must be even, not ${q.columns}.`);
  }
  assertFrequencyBase(position.base);
  const options = { ...(position.base !== undefined ? { base: position.base } : {}), ...(position.pairing ? { pairing: position.pairing } : {}) };
  return {
    query: query.map((row, i) => applyRoPE(row, i, options)),
    key: key.map((row, j) => applyRoPE(row, j, options)),
  };
}
// #endregion

// #region self-attention-with-positions
/** Self-attention on token embeddings (no position added yet), with exactly one positional method. */
export function selfAttentionWithPositions(
  embeddings: Matrix,
  weights: ProjectionWeights,
  position: PositionOption,
  options: AttentionOptions = {},
): PositionedSelfAttentionResult {
  const { input, positions } = addPositions(embeddings, position); //        before projection
  const qkv = createQueryKeyValue(input, weights);
  const rotated = applyRotaryPositions(qkv.query, qkv.key, position); //     after projection
  const result = scaledDotProductAttention(rotated?.query ?? qkv.query, rotated?.key ?? qkv.key, qkv.value, options);
  return {
    ...result,
    ...qkv,
    input,
    method: position.method,
    embeddings: copyRows(embeddings),
    positions,
    rotatedQuery: rotated?.query ?? null,
    rotatedKey: rotated?.key ?? null,
  };
}
// #endregion
