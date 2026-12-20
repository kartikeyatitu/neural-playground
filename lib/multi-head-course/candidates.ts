/**
 * Candidate implementations for the Multi-Head Attention Implement exercises ("find the correct
 * implementation"). Exactly one candidate per exercise is correct; the others contain realistic
 * bugs. Each `// #region` is shown on the page and is the code that actually runs. They are small,
 * plain versions written for reading; the tested library is lib/attention. Where a candidate needs
 * a step another lesson covers (attention inside one head, RoPE), it calls the library for it, so
 * the three versions differ only in the step being taught.
 */
import { scaledDotProductAttention } from "../attention/scaled-dot-product";
import { applyRoPE } from "../positional/rope";

type Matrix = readonly (readonly number[])[];

// ── Lesson 1: resolving the head widths ─────────────────────────────────────

type HeadWidths = { dK: number; dV: number };

// #region resolve-v1
export function resolveV1(dModel: number, heads: number, dK?: number, dV?: number): HeadWidths {
  const width = Math.floor(dModel / heads);
  return { dK: dK ?? width, dV: dV ?? width };
}
// #endregion

// #region resolve-v2
export function resolveV2(dModel: number, heads: number, dK?: number, dV?: number): HeadWidths {
  if (!Number.isInteger(heads) || heads < 1) throw new RangeError("heads must be a whole number ≥ 1");
  if (dModel % heads !== 0) throw new RangeError("d_model must divide evenly into the heads");
  return { dK: dK ?? dModel / heads, dV: dV ?? dModel / heads };
}
// #endregion

// #region resolve-v3
export function resolveV3(dModel: number, heads: number, dK?: number, dV?: number): HeadWidths {
  if (!Number.isInteger(heads) || heads < 1) throw new RangeError("heads must be a whole number ≥ 1");
  if ((dK === undefined || dV === undefined) && dModel % heads !== 0) {
    throw new RangeError("d_model must divide evenly into the heads, or give d_k and d_v");
  }
  return { dK: dK ?? dModel / heads, dV: dV ?? dModel / heads };
}
// #endregion

// ── Lesson 2: splitting a packed tensor into heads ──────────────────────────

// #region split-v1
export function splitV1(packed: Matrix, heads: number): number[][][] {
  const rows = packed.length / heads;
  return Array.from({ length: heads }, (_, h) => packed.slice(h * rows, (h + 1) * rows).map((row) => [...row]));
}
// #endregion

// #region split-v2
export function splitV2(packed: Matrix, heads: number): number[][][] {
  const columns = packed[0]?.length ?? 0;
  if (columns % heads !== 0) throw new RangeError("The columns must split evenly into the heads");
  const width = columns / heads;
  return Array.from({ length: heads }, (_, h) => packed.map((row) => row.slice(h * width, (h + 1) * width)));
}
// #endregion

// #region split-v3
export function splitV3(packed: Matrix, heads: number): number[][][] {
  return Array.from({ length: heads }, (_, h) => packed.map((row) => row.filter((_, c) => c % heads === h)));
}
// #endregion

// ── Lesson 3: one head's own projection ─────────────────────────────────────

/** Row-by-column product (shapes are checked by the tests' inputs). */
const multiply = (a: Matrix, b: Matrix): number[][] =>
  a.map((row) => Array.from({ length: b[0]?.length ?? 0 }, (_, j) => row.reduce((sum, x, k) => sum + x * (b[k]?.[j] ?? 0), 0)));

// #region head-projection-v1
export function headProjectionV1(x: Matrix, packedW: Matrix, head: number, dK: number): number[][] {
  const wHead = packedW.map((row) => row.slice(head * dK, (head + 1) * dK));
  return multiply(x, wHead);
}
// #endregion

// #region head-projection-v2
export function headProjectionV2(x: Matrix, packedW: Matrix, head: number, dK: number): number[][] {
  const wHead = packedW.slice(head * dK, (head + 1) * dK);
  return multiply(x, wHead);
}
// #endregion

// #region head-projection-v3
export function headProjectionV3(x: Matrix, packedW: Matrix, head: number, dK: number): number[][] {
  const wHead = packedW.map((row) => row.slice(head * dK + 1, (head + 1) * dK + 1));
  return multiply(x, wHead);
}
// #endregion

// ── Lesson 4: one packed product, then split ────────────────────────────────

// #region packed-v1
export function packedV1(x: Matrix, packedW: Matrix, heads: number): number[][][] {
  const width = (x[0]?.length ?? 0) / heads;
  return Array.from({ length: heads }, (_, h) => multiply(x, packedW).map((row) => row.slice(h * width, (h + 1) * width)));
}
// #endregion

// #region packed-v2
export function packedV2(x: Matrix, packedW: Matrix, heads: number): number[][][] {
  const product = multiply(x, packedW);
  return Array.from({ length: heads }, (_, h) => product.map((row) => row.slice(h * heads, (h + 1) * heads)));
}
// #endregion

// #region packed-v3
export function packedV3(x: Matrix, packedW: Matrix, heads: number): number[][][] {
  const product = multiply(x, packedW); //                 [n, h·d_k] in one product
  const width = (product[0]?.length ?? 0) / heads; //      d_k: the packed width over h
  return Array.from({ length: heads }, (_, h) => product.map((row) => row.slice(h * width, (h + 1) * width)));
}
// #endregion

// ── Lesson 5: attention in every head ───────────────────────────────────────

// #region attend-heads-v1
export function attendHeadsV1(q: readonly Matrix[], k: readonly Matrix[], v: readonly Matrix[]): number[][][] {
  const packedWidth = q.length * (q[0]?.[0]?.length ?? 1);
  return q.map((qHead, h) => scaledDotProductAttention(qHead, k[h] ?? [], v[h] ?? [], { scale: 1 / Math.sqrt(packedWidth) }).output);
}
// #endregion

// #region attend-heads-v2
export function attendHeadsV2(q: readonly Matrix[], k: readonly Matrix[], v: readonly Matrix[]): number[][][] {
  return q.map((qHead, h) => scaledDotProductAttention(qHead, k[h] ?? [], v[h] ?? []).output);
}
// #endregion

// #region attend-heads-v3
export function attendHeadsV3(q: readonly Matrix[], k: readonly Matrix[], v: readonly Matrix[]): number[][][] {
  const shared = scaledDotProductAttention(q[0] ?? [], k[0] ?? [], v[0] ?? []).weights;
  return v.map((vHead) => multiply(shared, vHead));
}
// #endregion

// ── Lesson 6: the mask every head shares ────────────────────────────────────

// #region head-mask-v1
export function headMaskV1(n: number, causal: boolean, realTokens: readonly boolean[]): boolean[][] {
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (causal && j <= i) || (realTokens[j] ?? false)));
}
// #endregion

// #region head-mask-v2
export function headMaskV2(n: number, causal: boolean, realTokens: readonly boolean[]): boolean[][] {
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (!causal || j < i) && (realTokens[j] ?? false)));
}
// #endregion

// #region head-mask-v3
export function headMaskV3(n: number, causal: boolean, realTokens: readonly boolean[]): boolean[][] {
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (!causal || j <= i) && (realTokens[j] ?? false)));
}
// #endregion

// ── Lesson 7: RoPE in every head ────────────────────────────────────────────

type HeadTensors = { q: number[][][]; k: number[][][]; v: number[][][] };
const cut = (packed: Matrix, heads: number): number[][][] => {
  const width = (packed[0]?.length ?? 0) / heads;
  return Array.from({ length: heads }, (_, h) => packed.map((row) => row.slice(h * width, (h + 1) * width)));
};
const rotateRows = (m: Matrix) => m.map((row, position) => applyRoPE(row, position));

// #region rope-heads-v1
export function ropeHeadsV1(q: Matrix, k: Matrix, v: Matrix, heads: number): HeadTensors {
  return { q: cut(q, heads).map(rotateRows), k: cut(k, heads).map(rotateRows), v: cut(v, heads).map(rotateRows) };
}
// #endregion

// #region rope-heads-v2
export function ropeHeadsV2(q: Matrix, k: Matrix, v: Matrix, heads: number): HeadTensors {
  return { q: cut(rotateRows(q), heads), k: cut(rotateRows(k), heads), v: cut(v, heads) };
}
// #endregion

// #region rope-heads-v3
export function ropeHeadsV3(q: Matrix, k: Matrix, v: Matrix, heads: number): HeadTensors {
  return { q: cut(q, heads).map(rotateRows), k: cut(k, heads).map(rotateRows), v: cut(v, heads) };
}
// #endregion

// ── Lesson 8: concatenating the head outputs ────────────────────────────────

// #region concat-v1
export function concatV1(heads: readonly Matrix[]): number[][] {
  return heads.flatMap((head) => head.map((row) => [...row]));
}
// #endregion

// #region concat-v2
export function concatV2(heads: readonly Matrix[]): number[][] {
  const first = heads[0] ?? [];
  return first.map((_, i) => heads.flatMap((head) => head[i] ?? []));
}
// #endregion

// #region concat-v3
export function concatV3(heads: readonly Matrix[]): number[][] {
  const first = heads[0] ?? [];
  return first.map((row, i) => row.flatMap((_, c) => heads.map((head) => head[i]?.[c] ?? 0)));
}
// #endregion

// ── Lesson 9: the output projection ─────────────────────────────────────────

// #region output-projection-v1
export function outputProjectionV1(concat: Matrix, wO: Matrix, bO?: readonly number[]): number[][] {
  return multiply(concat, wO).map((row) => row.map((value) => value + (bO?.[0] ?? 0)));
}
// #endregion

// #region output-projection-v2
export function outputProjectionV2(concat: Matrix, wO: Matrix, bO?: readonly number[]): number[][] {
  return multiply(concat, wO).map((row, i) => row.map((value) => value + (bO?.[i] ?? 0)));
}
// #endregion

// #region output-projection-v3
export function outputProjectionV3(concat: Matrix, wO: Matrix, bO?: readonly number[]): number[][] {
  return multiply(concat, wO).map((row) => row.map((value, j) => value + (bO?.[j] ?? 0)));
}
// #endregion

// ── Lesson 10: the complete layer ───────────────────────────────────────────

type Layer = { wq: Matrix; wk: Matrix; wv: Matrix; wo: Matrix };

// #region multi-head-v1
export function multiHeadV1(x: Matrix, { wq, wk, wv, wo }: Layer, heads: number): number[][] {
  const q = cut(multiply(x, wq), heads);
  const k = cut(multiply(x, wk), heads);
  const v = cut(multiply(x, wv), heads);
  const outputs = q.map((qHead, h) => scaledDotProductAttention(qHead, k[h] ?? [], v[h] ?? []).output);
  return multiply(concatV2(outputs), wo);
}
// #endregion

// #region multi-head-v2
export function multiHeadV2(x: Matrix, { wq, wk, wv, wo }: Layer, heads: number): number[][] {
  const q = cut(multiply(x, wq), heads);
  const k = cut(multiply(x, wk), heads);
  const v = cut(multiply(x, wv), heads);
  const outputs = q.map((qHead, h) => scaledDotProductAttention(qHead, k[h] ?? [], v[h] ?? []).output);
  const average = (outputs[0] ?? []).map((row, i) => row.map((_, c) => outputs.reduce((s, o) => s + (o[i]?.[c] ?? 0), 0) / heads));
  return multiply(average, wo);
}
// #endregion

// #region multi-head-v3
export function multiHeadV3(x: Matrix, { wq, wk, wv, wo }: Layer, heads: number): number[][] {
  const q = cut(multiply(x, wq), heads);
  const k = cut(multiply(x, wk), heads);
  const v = cut(multiply(x, wv), heads);
  const outputs = q.map((qHead, h) => scaledDotProductAttention(qHead, k[h] ?? [], v[h] ?? []).output);
  return multiply(concatV2([...outputs].reverse()), wo);
}
// #endregion

// ── Lesson 11: counting parameters ──────────────────────────────────────────

// #region parameters-v1
export function parametersV1(dModel: number, heads: number, dK: number, dV: number): number {
  return dModel * heads * (2 * dK + dV) + dModel * dModel + heads * (2 * dK + dV) + dModel;
}
// #endregion

// #region parameters-v2
export function parametersV2(dModel: number, heads: number, dK: number, dV: number): number {
  const projections = dModel * heads * (2 * dK + dV); // Wq, Wk, Wv
  const output = heads * dV * dModel; //                 W_O
  const biases = heads * (2 * dK + dV) + dModel; //       bq, bk, bv, b_O
  return projections + output + biases;
}
// #endregion

// #region parameters-v3
export function parametersV3(dModel: number, heads: number, dK: number, dV: number): number {
  return dModel * heads * (2 * dK + dV) + heads * dV * dModel + 4 * dModel;
}
// #endregion

// ── Lesson 12: a safe softmax row ───────────────────────────────────────────

type SafeRow = { weights: number[]; fullyMasked: boolean };

// #region safe-row-v1
export function safeRowV1(scores: readonly number[], allowed: readonly boolean[]): SafeRow {
  const exps = scores.map((s, j) => (allowed[j] ? Math.exp(s) : 0));
  const total = exps.reduce((sum, e) => sum + e, 0);
  return { weights: exps.map((e) => e / total), fullyMasked: !allowed.some(Boolean) };
}
// #endregion

// #region safe-row-v2
export function safeRowV2(scores: readonly number[], allowed: readonly boolean[]): SafeRow {
  const masked = scores.map((s, j) => (allowed[j] ? s : -1e9));
  const max = Math.max(...masked);
  const exps = masked.map((s) => Math.exp(s - max));
  const total = exps.reduce((sum, e) => sum + e, 0);
  return { weights: exps.map((e) => e / total), fullyMasked: !allowed.some(Boolean) };
}
// #endregion

// #region safe-row-v3
export function safeRowV3(scores: readonly number[], allowed: readonly boolean[]): SafeRow {
  if (!allowed.some(Boolean)) return { weights: scores.map(() => 0), fullyMasked: true };
  const max = Math.max(...scores.filter((_, j) => allowed[j]));
  const exps = scores.map((s, j) => (allowed[j] ? Math.exp(s - max) : 0));
  const total = exps.reduce((sum, e) => sum + e, 0);
  return { weights: exps.map((e) => e / total), fullyMasked: false };
}
// #endregion
