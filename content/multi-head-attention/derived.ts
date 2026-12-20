/**
 * Small pure calculations the Multi-Head Attention figures need beyond lib/attention: the terms of
 * a matrix product (so a figure can show each multiplication), weight entropy, head differences,
 * and key/value cache sizes for multi-head, grouped-query and multi-query attention.
 * The attention itself is never computed here; it always comes from lib/attention.
 */
import type { Matrix } from "../../lib/embeddings/vector-math";
import { AttentionError } from "../../lib/attention/errors";
import { assertMatrix } from "../../lib/attention/validate";

/** terms[i][j][k] = left[i][k] · right[k][j]. Summing terms[i][j] gives (left·right)[i][j]. */
export function productTerms(left: Matrix, right: Matrix): number[][][] {
  const l = assertMatrix(left, "The left matrix");
  const r = assertMatrix(right, "The right matrix");
  if (l.columns !== r.rows) {
    throw new AttentionError("shape-mismatch", `The left matrix has ${l.columns} columns but the right matrix has ${r.rows} rows.`);
  }
  return left.map((row) => Array.from({ length: r.columns }, (_, j) => row.map((value, k) => value * (right[k]?.[j] ?? 0))));
}

/**
 * Shannon entropy of one row of attention weights, in bits: 0 when all the weight is on one key,
 * log2(n) when it is spread evenly over n keys. Zero weights (masked keys) contribute nothing.
 */
export function weightEntropy(weights: readonly number[]): number {
  if (!weights.every((w) => Number.isFinite(w) && w >= 0)) {
    throw new AttentionError("non-finite", "Attention weights must be finite and at least 0.");
  }
  return weights.reduce((sum, w) => (w > 0 ? sum - w * Math.log2(w) : sum), 0);
}

/** |a − b| for two equally shaped matrices. */
export function absoluteDifference(a: Matrix, b: Matrix): number[][] {
  const sa = assertMatrix(a, "The first matrix");
  const sb = assertMatrix(b, "The second matrix");
  if (sa.rows !== sb.rows || sa.columns !== sb.columns) throw new AttentionError("shape-mismatch", "Both matrices must have the same shape.");
  return a.map((row, i) => row.map((value, j) => Math.abs(value - (b[i]?.[j] ?? 0))));
}

/**
 * Numbers a decoder keeps per token and per layer in its key/value cache: one key and one value
 * vector (d_k numbers each) for every key/value head. Multi-head attention has as many key/value
 * heads as query heads; multi-query attention has one; grouped-query attention has a number in
 * between that divides the query heads evenly (each group of query heads shares one key/value head).
 */
export function kvCacheValuesPerToken(queryHeads: number, kvHeads: number, dK: number): number {
  if (!Number.isSafeInteger(queryHeads) || queryHeads < 1) {
    throw new AttentionError("invalid-heads", `The number of query heads must be a whole number of at least 1, not ${queryHeads}.`);
  }
  if (!Number.isSafeInteger(kvHeads) || kvHeads < 1 || kvHeads > queryHeads || queryHeads % kvHeads !== 0) {
    throw new AttentionError(
      "invalid-heads",
      `The number of key/value heads must be a whole number from 1 to ${queryHeads} that divides ${queryHeads}, not ${kvHeads}.`,
    );
  }
  if (!Number.isSafeInteger(dK) || dK < 1) throw new AttentionError("invalid-dimension", `d_k must be a whole number of at least 1, not ${dK}.`);
  return 2 * kvHeads * dK;
}

/** The key/value head that query head q reads, when kvHeads key/value heads are shared by queryHeads query heads. */
export function kvHeadForQueryHead(queryHead: number, queryHeads: number, kvHeads: number): number {
  kvCacheValuesPerToken(queryHeads, kvHeads, 1);
  if (!Number.isInteger(queryHead) || queryHead < 0 || queryHead >= queryHeads) {
    throw new AttentionError("invalid-heads", `The query head must be a whole number from 0 to ${queryHeads - 1}, not ${queryHead}.`);
  }
  return Math.floor(queryHead / (queryHeads / kvHeads));
}

/** Running totals of a list of terms: [t0, t0 + t1, …]. The last entry is the full sum. */
export function runningSums(terms: readonly number[]): number[] {
  let total = 0;
  return terms.map((term) => (total += term));
}

/**
 * How much each head contributes to each output feature after W^O. With terms[r] = concat[r] · W^O[r][j]
 * for one token and one output feature j, head h contributes the sum of terms over its block of d_v
 * columns (rows of W^O). The contributions of all heads add up to the output feature.
 */
export function headContributions(terms: readonly number[], dV: number): number[] {
  if (!Number.isSafeInteger(dV) || dV < 1 || terms.length % dV !== 0) {
    throw new AttentionError("shape-mismatch", `${terms.length} terms cannot be grouped into heads of width ${dV}.`);
  }
  return Array.from({ length: terms.length / dV }, (_, h) => terms.slice(h * dV, (h + 1) * dV).reduce((sum, t) => sum + t, 0));
}

/** True when every matrix has the same shape and values as the first, within the tolerance. */
export function allMatricesEqual(matrices: readonly Matrix[], tolerance = 1e-12): boolean {
  const [first, ...rest] = matrices;
  if (!first) return true;
  return rest.every(
    (m) => m.length === first.length && m.every((row, i) => row.length === (first[i]?.length ?? -1) && row.every((v, j) => Math.abs(v - (first[i]?.[j] ?? Number.NaN)) <= tolerance)),
  );
}

/**
 * The signed angle in radians, in (−π, π], that turns 2-D vector a onto the direction of b
 * (positive = counter-clockwise). 0 when either vector has length 0, since it has no direction.
 */
export function signedAngle(a: readonly [number, number], b: readonly [number, number]): number {
  const [ax, ay] = a;
  const [bx, by] = b;
  if ((ax === 0 && ay === 0) || (bx === 0 && by === 0)) return 0;
  return Math.atan2(ax * by - ay * bx, ax * bx + ay * by);
}
