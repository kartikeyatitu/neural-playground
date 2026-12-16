/**
 * Candidate implementations for the Positional Encoding Implement exercises ("find the correct
 * implementation"). Exactly one candidate per exercise is correct; the others contain realistic
 * bugs. Each `// #region` is shown on the page and is the code that actually runs.
 */
import { dot, type Matrix, type Vector } from "../embeddings/vector-math";
import { projectRows } from "../positional/pipeline";
import { applyRoPE, calculateAttentionScore, ropeFrequencies, rotateVectorPair } from "../positional/rope";
import { createSinusoidalEncoding, sinusoidalValue } from "../positional/sinusoidal";

// ── Lesson 1: a position vector of the right width ─────────────────────────

// #region position-vector-v1
export function createPositionVectorV1(components: readonly number[], dModel: number): number[] {
  if (components.length > dModel) throw new RangeError(`Expected ${dModel} components, got ${components.length}`);
  return [...components];
}
// #endregion

// #region position-vector-v2
export function createPositionVectorV2(components: readonly number[], dModel: number): number[] {
  if (!Number.isInteger(dModel) || dModel < 1) throw new RangeError("d_model must be a whole number of at least 1");
  if (components.length !== dModel) throw new RangeError(`Expected ${dModel} components, got ${components.length}`);
  if (!components.every(Number.isFinite)) throw new RangeError("Every component must be a finite number");
  return [...components];
}
// #endregion

// #region position-vector-v3
export function createPositionVectorV3(components: readonly number[], dModel: number): number[] {
  if (components.length !== dModel) throw new RangeError(`Expected ${dModel} components, got ${components.length}`);
  return [...components];
}
// #endregion

// ── Lesson 2: one sinusoidal encoding vector ───────────────────────────────

// #region sinusoidal-v1
export function sinusoidalV1(position: number, d: number): number[] {
  return Array.from({ length: d }, (_, dimension) => {
    const angle = position / 10000 ** (dimension / d);
    return dimension % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
  });
}
// #endregion

// #region sinusoidal-v2
export function sinusoidalV2(position: number, d: number): number[] {
  return Array.from({ length: d }, (_, dimension) => {
    const pair = Math.floor(dimension / 2);
    const angle = position / 10000 ** ((2 * pair) / d);
    return dimension % 2 === 0 ? Math.cos(angle) : Math.sin(angle);
  });
}
// #endregion

// #region sinusoidal-v3
export function sinusoidalV3(position: number, d: number): number[] {
  return Array.from({ length: d }, (_, dimension) => {
    const pair = Math.floor(dimension / 2);
    const angle = position / 10000 ** ((2 * pair) / d);
    return dimension % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
  });
}
// #endregion

// ── Lesson 3: the whole encoding matrix ────────────────────────────────────

// #region matrix-v1
export function encodingMatrixV1(length: number, d: number): number[][] {
  return Array.from({ length: d }, (_, dimension) =>
    Array.from({ length }, (_, position) => sinusoidalValue(position, dimension, d)),
  );
}
// #endregion

// #region matrix-v2
export function encodingMatrixV2(length: number, d: number): number[][] {
  return Array.from({ length }, (_, row) => createSinusoidalEncoding(row + 1, d));
}
// #endregion

// #region matrix-v3
export function encodingMatrixV3(length: number, d: number): number[][] {
  if (!Number.isInteger(length) || length < 1) throw new RangeError("The sequence length must be a whole number of at least 1");
  return Array.from({ length }, (_, position) => createSinusoidalEncoding(position, d));
}
// #endregion

// ── Lesson 4: X = E + PE for a sequence ────────────────────────────────────

// #region add-encodings-v1
export function addEncodingsV1(embeddings: Matrix, pe: Matrix): number[][] {
  return embeddings.map((e, i) => e.map((x, k) => x + (pe[k]?.[i] ?? 0)));
}
// #endregion

// #region add-encodings-v2
export function addEncodingsV2(embeddings: Matrix, pe: Matrix): number[][] {
  if (pe.length < embeddings.length) throw new RangeError(`Only ${pe.length} positions for ${embeddings.length} tokens`);
  return embeddings.map((e, i) => {
    const p = pe[i] ?? [];
    if (p.length !== e.length) throw new RangeError("Token and position vectors must have the same width");
    return e.map((x, k) => x + (p[k] ?? 0));
  });
}
// #endregion

// #region add-encodings-v3
export function addEncodingsV3(embeddings: Matrix, pe: Matrix): number[][] {
  return embeddings.map((e, i) => e.map((x, k) => x * (pe[i]?.[k] ?? 0)));
}
// #endregion

// ── Lesson 5: looking up a learned position vector ─────────────────────────

// #region lookup-v1
export function lookupV1(table: Matrix, position: number): Vector {
  const row = table[position - 1];
  if (!row) throw new RangeError(`No row for position ${position}`);
  return row;
}
// #endregion

// #region lookup-v2
export function lookupV2(table: Matrix, position: number): Vector {
  const last = table.length - 1;
  return table[Math.min(Math.max(position, 0), last)] ?? [];
}
// #endregion

// #region lookup-v3
export function lookupV3(table: Matrix, position: number): Vector {
  if (!Number.isInteger(position) || position < 0) throw new RangeError("A position is a whole number from 0");
  const row = table[position];
  if (!row) throw new RangeError(`The table has rows for positions 0 to ${table.length - 1}`);
  return row;
}
// #endregion

// ── Lesson 6: rotating a 2D point ──────────────────────────────────────────

// #region rotate-v1
export function rotateV1(x: number, y: number, theta: number): [number, number] {
  if (![x, y, theta].every(Number.isFinite)) throw new RangeError("Inputs must be finite");
  const cos = Math.cos(theta);
  const sin = Math.sin(theta);
  return [x * cos + y * sin, -x * sin + y * cos];
}
// #endregion

// #region rotate-v2
export function rotateV2(x: number, y: number, theta: number): [number, number] {
  if (![x, y, theta].every(Number.isFinite)) throw new RangeError("Inputs must be finite");
  const cos = Math.cos(theta);
  const sin = Math.sin(theta);
  x = x * cos - y * sin;
  y = x * sin + y * cos;
  return [x, y];
}
// #endregion

// #region rotate-v3
export function rotateV3(x: number, y: number, theta: number): [number, number] {
  if (![x, y, theta].every(Number.isFinite)) throw new RangeError("Inputs must be finite");
  const cos = Math.cos(theta);
  const sin = Math.sin(theta);
  return [x * cos - y * sin, x * sin + y * cos];
}
// #endregion

// ── Lesson 7: RoPE on one vector ───────────────────────────────────────────

// #region rope-v1
export function ropeV1(v: readonly number[], position: number): number[] {
  const d = v.length;
  const out = [...v];
  for (let i = 0; i < d / 2; i += 1) {
    const theta = 10000 ** (-i / d);
    [out[2 * i], out[2 * i + 1]] = rotateVectorPair(v[2 * i] ?? 0, v[2 * i + 1] ?? 0, position * theta);
  }
  return out;
}
// #endregion

// #region rope-v2
export function ropeV2(v: readonly number[], position: number): number[] {
  const d = v.length;
  const out = [...v];
  for (let i = 0; i < d / 2; i += 1) {
    [out[2 * i], out[2 * i + 1]] = rotateVectorPair(v[2 * i] ?? 0, v[2 * i + 1] ?? 0, position);
  }
  return out;
}
// #endregion

// #region rope-v3
export function ropeV3(v: readonly number[], position: number): number[] {
  if (v.length === 0 || v.length % 2 !== 0) throw new RangeError("RoPE needs an even number of dimensions");
  const out = [...v];
  ropeFrequencies(v.length).forEach((theta, i) => {
    [out[2 * i], out[2 * i + 1]] = rotateVectorPair(v[2 * i] ?? 0, v[2 * i + 1] ?? 0, position * theta);
  });
  return out;
}
// #endregion

// ── Lesson 8: the attention score of a rotated query and key ───────────────

// #region rope-score-v1
export function ropeScoreV1(query: Vector, key: Vector, m: number, n: number): number {
  const q = applyRoPE(query, n);
  const k = applyRoPE(key, m);
  return dot(q, k) / Math.sqrt(q.length);
}
// #endregion

// #region rope-score-v2
export function ropeScoreV2(query: Vector, key: Vector, m: number, n: number): number {
  const q = applyRoPE(query, m);
  const k = applyRoPE(key, n);
  return dot(q, k) / q.length;
}
// #endregion

// #region rope-score-v3
export function ropeScoreV3(query: Vector, key: Vector, m: number, n: number): number {
  const q = applyRoPE(query, m);
  const k = applyRoPE(key, n);
  return dot(q, k) / Math.sqrt(q.length);
}
// #endregion

// ── Lesson 9: are two scores the same? ─────────────────────────────────────

// #region same-score-v1
export function sameScoreV1(a: number, b: number): boolean {
  return a === b;
}
// #endregion

// #region same-score-v2
export function sameScoreV2(a: number, b: number): boolean {
  return Math.abs(a - b) <= 1e-9;
}
// #endregion

// #region same-score-v3
export function sameScoreV3(a: number, b: number): boolean {
  return Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b));
}
// #endregion

// ── Lesson 10: RoPE attention scores for a whole sequence ──────────────────

// #region rope-scores-v1
export function ropeScoresV1(inputs: Matrix, wq: Matrix, wk: Matrix): number[][] {
  const rotated = inputs.map((x, position) => applyRoPE(x, position));
  const queries = projectRows(rotated, wq);
  const keys = projectRows(rotated, wk);
  return queries.map((q) => keys.map((k) => calculateAttentionScore(q, k, { scaled: true })));
}
// #endregion

// #region rope-scores-v2
export function ropeScoresV2(inputs: Matrix, wq: Matrix, wk: Matrix): number[][] {
  const queries = projectRows(inputs, wq).map((q, i) => applyRoPE(q, i));
  const keys = projectRows(inputs, wk).map((k, j) => applyRoPE(k, j));
  const dModel = inputs[0]?.length ?? 1;
  return queries.map((q) => keys.map((k) => dot(q, k) / Math.sqrt(dModel)));
}
// #endregion

// #region rope-scores-v3
export function ropeScoresV3(inputs: Matrix, wq: Matrix, wk: Matrix): number[][] {
  const queries = projectRows(inputs, wq).map((q, i) => applyRoPE(q, i));
  const keys = projectRows(inputs, wk).map((k, j) => applyRoPE(k, j));
  return queries.map((q) => keys.map((k) => calculateAttentionScore(q, k, { scaled: true })));
}
// #endregion
