/**
 * Candidate implementations for the Self-Attention Implement exercises ("find the correct
 * implementation"). Exactly one candidate per exercise is correct; the others contain realistic
 * bugs. Each `// #region` is shown on the page and is the code that actually runs. They are
 * deliberately small, plain versions for reading; the tested library is lib/attention.
 */
import { softmax as librarySoftmax } from "../attention/softmax";
import { createSinusoidalEncoding } from "../positional/sinusoidal";
import { applyRoPE } from "../positional/rope";

type Matrix = readonly (readonly number[])[];
type Mask = readonly (readonly boolean[])[];

// ── Lesson 1: the shape of a matrix ────────────────────────────────────────

// #region shape-v1
export function shapeV1(matrix: Matrix): [number, number] {
  if (matrix.length === 0) throw new RangeError("A matrix needs at least one row");
  return [matrix[0]?.length ?? 0, matrix.length];
}
// #endregion

// #region shape-v2
export function shapeV2(matrix: Matrix): [number, number] {
  if (matrix.length === 0) throw new RangeError("A matrix needs at least one row");
  return [matrix.length, matrix[0]?.length ?? 0];
}
// #endregion

// #region shape-v3
export function shapeV3(matrix: Matrix): [number, number] {
  const rows = matrix.length;
  const columns = matrix[0]?.length ?? 0;
  if (rows === 0 || columns === 0) {
    throw new RangeError("A matrix needs at least one row and one column");
  }
  if (matrix.some((row) => row.length !== columns)) {
    throw new RangeError("Every row must have the same length");
  }
  return [rows, columns];
}
// #endregion

// ── Lesson 2: transpose ─────────────────────────────────────────────────────

// #region transpose-v1
export function transposeV1(matrix: Matrix): number[][] {
  return matrix.map((row, i) => row.map((_, j) => matrix[i]?.[j] ?? 0));
}
// #endregion

// #region transpose-v2
export function transposeV2(matrix: Matrix): number[][] {
  const n = matrix.length;
  return Array.from({ length: n }, (_, j) =>
    Array.from({ length: n }, (_, i) => matrix[i]?.[j] ?? 0),
  );
}
// #endregion

// #region transpose-v3
export function transposeV3(matrix: Matrix): number[][] {
  const rows = matrix.length;
  const columns = matrix[0]?.length ?? 0;
  return Array.from({ length: columns }, (_, j) =>
    Array.from({ length: rows }, (_, i) => matrix[i]?.[j] ?? 0),
  );
}
// #endregion

// ── Lesson 3: matrix multiplication ─────────────────────────────────────────

/** The dot product of two equally long rows. */
const dot = (a: readonly number[], b: readonly number[]) =>
  a.reduce((sum, x, k) => sum + x * (b[k] ?? 0), 0);

// #region matmul-v1
export function matmulV1(a: Matrix, b: Matrix): number[][] {
  if ((a[0]?.length ?? 0) !== b.length) throw new RangeError("Inner sizes must match");
  return a.map((row) => b.map((other) => dot(row, other)));
}
// #endregion

// #region matmul-v2
export function matmulV2(a: Matrix, b: Matrix): number[][] {
  if ((a[0]?.length ?? 0) !== b.length) throw new RangeError("Inner sizes must match");
  const columns = b[0]?.length ?? 0;
  return a.map((row) =>
    Array.from({ length: columns }, (_, j) =>
      row.reduce((sum, x, k) => sum + x * (b[k]?.[j] ?? 0), 0),
    ),
  );
}
// #endregion

// #region matmul-v3
export function matmulV3(a: Matrix, b: Matrix): number[][] {
  const columns = b[0]?.length ?? 0;
  return a.map((row) =>
    Array.from({ length: columns }, (_, j) =>
      row.reduce((sum, x, k) => sum + x * (b[k]?.[j] ?? 0), 0),
    ),
  );
}
// #endregion

// ── Lesson 4: linear projection with a bias ─────────────────────────────────

// #region projection-v1
export function projectionV1(x: Matrix, w: Matrix, bias: readonly number[]): number[][] {
  return matmulV2(x, w).map((row, i) => row.map((value) => value + (bias[i] ?? 0)));
}
// #endregion

// #region projection-v2
export function projectionV2(x: Matrix, w: Matrix, bias: readonly number[]): number[][] {
  const projected = matmulV2(x, transposeV3(w));
  return projected.map((row) => row.map((value, j) => value + (bias[j] ?? 0)));
}
// #endregion

// #region projection-v3
export function projectionV3(x: Matrix, w: Matrix, bias: readonly number[]): number[][] {
  if (bias.length !== (w[0]?.length ?? 0)) {
    throw new RangeError("The bias needs one value per output column");
  }
  return matmulV2(x, w).map((row) => row.map((value, j) => value + (bias[j] ?? 0)));
}
// #endregion

// ── Lesson 5: queries, keys and values ──────────────────────────────────────

interface Weights {
  wq: Matrix;
  wk: Matrix;
  wv: Matrix;
}

// #region qkv-v1
export function qkvV1(x: Matrix, { wq, wv }: Weights) {
  return { query: matmulV2(x, wq), key: matmulV2(x, wq), value: matmulV2(x, wv) };
}
// #endregion

// #region qkv-v2
export function qkvV2(x: Matrix, { wq, wk, wv }: Weights) {
  return { query: matmulV2(x, wq), key: matmulV2(x, wk), value: matmulV2(x, wv) };
}
// #endregion

// #region qkv-v3
export function qkvV3(x: Matrix, { wq, wk, wv }: Weights) {
  return { query: matmulV2(x, wq), key: matmulV2(x, wv), value: matmulV2(x, wk) };
}
// #endregion

// ── Lesson 6: attention scores ──────────────────────────────────────────────

// #region scores-v1
export function scoresV1(query: Matrix, key: Matrix): number[][] {
  return matmulV2(key, transposeV3(query));
}
// #endregion

// #region scores-v2
export function scoresV2(query: Matrix, key: Matrix): number[][] {
  if ((query[0]?.length ?? 0) !== (key[0]?.length ?? 0)) {
    throw new RangeError("Queries and keys need the same width");
  }
  return matmulV2(query, transposeV3(key));
}
// #endregion

// #region scores-v3
export function scoresV3(query: Matrix, key: Matrix): number[][] {
  if ((query[0]?.length ?? 0) !== (key[0]?.length ?? 0)) {
    throw new RangeError("Queries and keys need the same width");
  }
  return matmulV2(query, transposeV3(query));
}
// #endregion

// ── Lesson 7: scaling ───────────────────────────────────────────────────────

// #region scale-v1
export function scaleV1(scores: Matrix, dK: number, scale = 1 / Math.sqrt(dK)): number[][] {
  if (!Number.isFinite(scale) || scale <= 0) {
    throw new RangeError("The scale must be a finite number above 0");
  }
  return scores.map((row) => row.map((s) => s * scale));
}
// #endregion

// #region scale-v2
export function scaleV2(scores: Matrix, dK: number, scale = 1 / dK): number[][] {
  if (!Number.isFinite(scale) || scale <= 0) {
    throw new RangeError("The scale must be a finite number above 0");
  }
  return scores.map((row) => row.map((s) => s * scale));
}
// #endregion

// #region scale-v3
export function scaleV3(scores: Matrix, dK: number, scale = 1 / Math.sqrt(dK)): number[][] {
  return scores.map((row) => row.map((s) => s * scale));
}
// #endregion

// ── Lesson 8: stable softmax ────────────────────────────────────────────────

// #region softmax-v1
export function softmaxV1(values: readonly number[]): number[] {
  if (values.length === 0) throw new RangeError("Softmax needs at least one value");
  const exponentials = values.map((x) => Math.exp(x));
  const total = exponentials.reduce((sum, e) => sum + e, 0);
  return exponentials.map((e) => e / total);
}
// #endregion

// #region softmax-v2
export function softmaxV2(values: readonly number[]): number[] {
  if (values.length === 0) throw new RangeError("Softmax needs at least one value");
  if (values.some((x) => Number.isNaN(x) || x === Infinity)) {
    throw new RangeError("NaN and +∞ are not valid scores");
  }
  const max = Math.max(...values);
  if (max === -Infinity) throw new RangeError("Every value is −∞: softmax is undefined");
  const exponentials = values.map((x) => Math.exp(x - max));
  const total = exponentials.reduce((sum, e) => sum + e, 0);
  return exponentials.map((e) => e / total);
}
// #endregion

// #region softmax-v3
export function softmaxV3(values: readonly number[]): number[] {
  if (values.length === 0) throw new RangeError("Softmax needs at least one value");
  const max = Math.max(...values);
  const exponentials = values.map((x) => Math.exp(x - max));
  const total = exponentials.reduce((sum, e) => sum + e, 0);
  return exponentials.map((e) => e / total);
}
// #endregion

// ── Lesson 9: the causal mask ───────────────────────────────────────────────

// #region causal-v1
export function causalV1(n: number): boolean[][] {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => j < i),
  );
}
// #endregion

// #region causal-v2
export function causalV2(n: number): boolean[][] {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => j >= i),
  );
}
// #endregion

// #region causal-v3
export function causalV3(n: number): boolean[][] {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => j <= i),
  );
}
// #endregion

// ── Lesson 10: padding combined with the causal mask ───────────────────────

// #region padding-v1
export function paddingMaskV1(keyPadding: readonly boolean[], causal: boolean): boolean[][] {
  const n = keyPadding.length;
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (keyPadding[j] ?? false) || (causal && j <= i)),
  );
}
// #endregion

// #region padding-v2
export function paddingMaskV2(keyPadding: readonly boolean[], causal: boolean): boolean[][] {
  const n = keyPadding.length;
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (keyPadding[i] ?? false) && (!causal || j <= i)),
  );
}
// #endregion

// #region padding-v3
export function paddingMaskV3(keyPadding: readonly boolean[], causal: boolean): boolean[][] {
  const n = keyPadding.length;
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (keyPadding[j] ?? false) && (!causal || j <= i)),
  );
}
// #endregion

// ── Lesson 11: weighted sum of values ───────────────────────────────────────

// #region weighted-sum-v1
export function weightedSumV1(weights: readonly number[], values: Matrix): number[] {
  const width = values[0]?.length ?? 0;
  return Array.from({ length: width }, (_, c) =>
    values.reduce((sum, row, j) => sum + (weights[j] ?? 0) * (row[c] ?? 0), 0),
  );
}
// #endregion

// #region weighted-sum-v2
export function weightedSumV2(weights: readonly number[], values: Matrix): number[] {
  const width = values[0]?.length ?? 0;
  return Array.from({ length: width }, (_, c) =>
    values.reduce((sum, row) => sum + (row[c] ?? 0), 0) / values.length,
  );
}
// #endregion

// #region weighted-sum-v3
export function weightedSumV3(weights: readonly number[], values: Matrix): number[] {
  const width = values[0]?.length ?? 0;
  return Array.from({ length: width }, (_, c) =>
    values.reduce((sum, row) => sum + (weights[c] ?? 0) * (row[c] ?? 0), 0),
  );
}
// #endregion

// ── Lesson 12: scaled dot-product attention ─────────────────────────────────

const softmaxRow = (row: readonly number[]) => librarySoftmax(row);
/** Q·Kᵀ × 1/√dₖ, built from the correct versions above. */
const scaledScores = (query: Matrix, key: Matrix) => scaleV1(scoresV2(query, key), query[0]?.length ?? 1);

// #region attention-v1
export function attentionV1(query: Matrix, key: Matrix, value: Matrix, allowed: Mask): number[][] {
  const scores = scaledScores(query, key);
  const weights = scores.map((row) => softmaxRow(row));
  const masked = weights.map((row, i) =>
    row.map((w, j) => (allowed[i]?.[j] ? w : 0)),
  );
  return matmulV2(masked, value);
}
// #endregion

// #region attention-v2
export function attentionV2(query: Matrix, key: Matrix, value: Matrix, allowed: Mask): number[][] {
  const scores = scaledScores(query, key);
  const masked = scores.map((row, i) =>
    row.map((s, j) => (allowed[i]?.[j] ? s : -Infinity)),
  );
  const weights = masked.map((row) => softmaxRow(row));
  return matmulV2(weights, value);
}
// #endregion

// #region attention-v3
export function attentionV3(query: Matrix, key: Matrix, value: Matrix, allowed: Mask): number[][] {
  const scores = scaledScores(query, key);
  const masked = scores.map((row, i) =>
    row.map((s, j) => (allowed[i]?.[j] ? s : -Infinity)),
  );
  const columns = transposeV3(masked)
    .map((column) => softmaxRow(column));
  return matmulV2(transposeV3(columns), value);
}
// #endregion

// ── Lesson 13: self-attention ───────────────────────────────────────────────

const unmasked = (n: number) => Array.from({ length: n }, () => Array.from({ length: n }, () => true));

// #region self-attention-v1
export function selfAttentionV1(x: Matrix, { wq, wk }: Weights): number[][] {
  const query = matmulV2(x, wq);
  const key = matmulV2(x, wk);
  return attentionV2(query, key, x, unmasked(x.length));
}
// #endregion

// #region self-attention-v2
export function selfAttentionV2(x: Matrix, { wq, wv }: Weights): number[][] {
  const query = matmulV2(x, wq);
  const value = matmulV2(x, wv);
  return attentionV2(query, query, value, unmasked(x.length));
}
// #endregion

// #region self-attention-v3
export function selfAttentionV3(x: Matrix, { wq, wk, wv }: Weights): number[][] {
  const query = matmulV2(x, wq);
  const key = matmulV2(x, wk);
  const value = matmulV2(x, wv);
  return attentionV2(query, key, value, unmasked(x.length));
}
// #endregion

// ── Lesson 14: positions, applied once ──────────────────────────────────────

/** Adds the sinusoidal encoding of position i to row i. */
const withSinusoidal = (x: Matrix) =>
  x.map((row, i) => {
    const p = createSinusoidalEncoding(i, row.length);
    return row.map((value, c) => value + (p[c] ?? 0));
  });

// #region positions-v1
export function ropeAttentionV1(x: Matrix, { wq, wk, wv }: Weights): number[][] {
  const input = withSinusoidal(x);
  const query = matmulV2(input, wq).map((q, i) => applyRoPE(q, i));
  const key = matmulV2(input, wk).map((k, j) => applyRoPE(k, j));
  return attentionV2(query, key, matmulV2(input, wv), unmasked(x.length));
}
// #endregion

// #region positions-v2
export function ropeAttentionV2(x: Matrix, { wq, wk, wv }: Weights): number[][] {
  const query = matmulV2(x, wq).map((q, i) => applyRoPE(q, i));
  const key = matmulV2(x, wk).map((k, j) => applyRoPE(k, j));
  return attentionV2(query, key, matmulV2(x, wv), unmasked(x.length));
}
// #endregion

// #region positions-v3
export function ropeAttentionV3(x: Matrix, { wq, wk, wv }: Weights): number[][] {
  const query = matmulV2(x, wq).map((q, i) => applyRoPE(q, i));
  const key = matmulV2(x, wk).map((k, j) => applyRoPE(k, j));
  const value = matmulV2(x, wv).map((v, position) => applyRoPE(v, position));
  return attentionV2(query, key, value, unmasked(x.length));
}
// #endregion

// ── Lesson 15: a fully masked row ───────────────────────────────────────────

type MaskedRow = { weights: number[]; fullyMasked: boolean };

// #region masked-row-v1
export function maskedRowV1(scores: readonly number[], allowed: readonly boolean[]): MaskedRow {
  const masked = scores.map((s, j) => (allowed[j] ? s : -1e9));
  return { weights: softmaxRow(masked), fullyMasked: !allowed.some(Boolean) };
}
// #endregion

// #region masked-row-v2
export function maskedRowV2(scores: readonly number[], allowed: readonly boolean[]): MaskedRow {
  if (!allowed.some(Boolean)) return { weights: scores.map(() => 0), fullyMasked: true };
  const masked = scores.map((s, j) => (allowed[j] ? s : -Infinity));
  return { weights: softmaxRow(masked), fullyMasked: false };
}
// #endregion

// #region masked-row-v3
export function maskedRowV3(scores: readonly number[], allowed: readonly boolean[]): MaskedRow {
  const masked = scores.map((s, j) => (allowed[j] ? s : -Infinity));
  const max = Math.max(...masked);
  const exponentials = masked.map((s) => Math.exp(s - max));
  const total = exponentials.reduce((sum, e) => sum + e, 0);
  return { weights: exponentials.map((e) => e / total), fullyMasked: false };
}
// #endregion
