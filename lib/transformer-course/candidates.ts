/**
 * Candidate implementations for the Transformer Blocks Implement exercises. Exactly one candidate
 * per exercise is correct; the others contain realistic bugs. Each `// #region` is shown on the page
 * and is the code that runs. Where a candidate needs a step another lesson covers (attention, a
 * norm), it calls the tested library, so the three versions differ only in the step being taught.
 */
import { multiHeadAttention } from "../attention/multi-head";
import { BLOCK_ATTENTION, BLOCK_CONFIG, BLOCK_FFN } from "../../content/transformer-blocks/example-data";
import { erf, sigmoid } from "../transformer/activations";
import { feedForward, layerNorm } from "../transformer/layers";

type Matrix = readonly (readonly number[])[];

const multiply = (a: Matrix, b: Matrix): number[][] =>
  a.map((row) => Array.from({ length: b[0]?.length ?? 0 }, (_, j) => row.reduce((sum, x, k) => sum + x * (b[k]?.[j] ?? 0), 0)));

// ── Lesson 1: a linear layer ────────────────────────────────────────────────

// #region linear-v1
export function linearV1(x: Matrix, w: Matrix, b: readonly number[]): number[][] {
  return multiply(x, w).map((row, i) => row.map((v) => v + (b[i] ?? 0)));
}
// #endregion

// #region linear-v2
export function linearV2(x: Matrix, w: Matrix, b: readonly number[]): number[][] {
  return multiply(x, w).map((row) => row.map((v, j) => v + (b[j] ?? 0)));
}
// #endregion

// #region linear-v3
export function linearV3(x: Matrix, w: Matrix, b: readonly number[]): number[][] {
  return x.map((row) => w.map((column, j) => row.reduce((s, v, k) => s + v * (column[k] ?? 0), 0) + (b[j] ?? 0)));
}
// #endregion

// ── Lesson 2: exact GELU ────────────────────────────────────────────────────

// #region gelu-v1
export function geluV1(x: number): number {
  return 0.5 * x * (1 + erf(x / Math.SQRT2));
}
// #endregion

// #region gelu-v2
export function geluV2(x: number): number {
  return x * sigmoid(x);
}
// #endregion

// #region gelu-v3
export function geluV3(x: number): number {
  return 0.5 * x * (1 + erf(x));
}
// #endregion

// ── Lesson 3: a feed-forward network with ReLU ──────────────────────────────

const relu = (m: Matrix) => m.map((row) => row.map((v) => Math.max(0, v)));

// #region ffn-v1
export function ffnV1(x: Matrix, w1: Matrix, w2: Matrix): number[][] {
  return multiply(multiply(x, w1), w2);
}
// #endregion

// #region ffn-v2
export function ffnV2(x: Matrix, w1: Matrix, w2: Matrix): number[][] {
  return relu(multiply(multiply(x, w1), w2));
}
// #endregion

// #region ffn-v3
export function ffnV3(x: Matrix, w1: Matrix, w2: Matrix): number[][] {
  return multiply(relu(multiply(x, w1)), w2);
}
// #endregion

// ── Lesson 4: SwiGLU ────────────────────────────────────────────────────────

const siluAll = (m: Matrix) => m.map((row) => row.map((v) => v * sigmoid(v)));

// #region swiglu-v1
export function swiGluV1(x: Matrix, wGate: Matrix, wUp: Matrix, wDown: Matrix): number[][] {
  const gate = multiply(x, wGate);
  const up = siluAll(multiply(x, wUp));
  return multiply(gate.map((row, i) => row.map((g, j) => g * (up[i]?.[j] ?? 0))), wDown);
}
// #endregion

// #region swiglu-v2
export function swiGluV2(x: Matrix, wGate: Matrix, wUp: Matrix, wDown: Matrix): number[][] {
  const gate = siluAll(multiply(x, wGate));
  const up = multiply(x, wUp);
  return multiply(gate.map((row, i) => row.map((g, j) => g * (up[i]?.[j] ?? 0))), wDown);
}
// #endregion

// #region swiglu-v3
export function swiGluV3(x: Matrix, wGate: Matrix, wUp: Matrix, wDown: Matrix): number[][] {
  const gate = siluAll(multiply(x, wGate));
  const up = multiply(x, wUp);
  return multiply(gate.map((row, i) => row.map((g, j) => g + (up[i]?.[j] ?? 0))), wDown);
}
// #endregion

// ── Lesson 5: a residual connection ─────────────────────────────────────────

// #region residual-v1
export function residualV1(x: Matrix, update: Matrix): number[][] {
  return x.map((row, i) => row.map((v, j) => v + (update[i]?.[j] ?? 0)));
}
// #endregion

// #region residual-v2
export function residualV2(x: Matrix, update: Matrix): number[][] {
  return update.map((row) => [...row]);
}
// #endregion

// #region residual-v3
export function residualV3(x: Matrix, update: Matrix): number[][] {
  return x.map((row, i) => row.map((v, j) => v * (update[i]?.[j] ?? 0)));
}
// #endregion

// ── Lesson 6: LayerNorm (γ = 1, β = 0) ──────────────────────────────────────

const EPS = 1e-5;

// #region layer-norm-v1
export function layerNormV1(x: Matrix): number[][] {
  const columns = x[0]?.length ?? 0;
  const mean = Array.from({ length: columns }, (_, j) => x.reduce((s, row) => s + (row[j] ?? 0), 0) / x.length);
  const variance = Array.from({ length: columns }, (_, j) => x.reduce((s, row) => s + ((row[j] ?? 0) - (mean[j] ?? 0)) ** 2, 0) / x.length);
  return x.map((row) => row.map((v, j) => (v - (mean[j] ?? 0)) / Math.sqrt((variance[j] ?? 0) + EPS)));
}
// #endregion

// #region layer-norm-v2
export function layerNormV2(x: Matrix): number[][] {
  return x.map((row) => {
    const mean = row.reduce((s, v) => s + v, 0) / row.length;
    const variance = row.reduce((s, v) => s + (v - mean) ** 2, 0) / row.length;
    return row.map((v) => (v - mean) / Math.sqrt(variance + EPS));
  });
}
// #endregion

// #region layer-norm-v3
export function layerNormV3(x: Matrix): number[][] {
  return x.map((row) => {
    const mean = row.reduce((s, v) => s + v, 0) / row.length;
    const variance = row.reduce((s, v) => s + (v - mean) ** 2, 0) / (row.length - 1);
    return row.map((v) => (v - mean) / Math.sqrt(variance + EPS));
  });
}
// #endregion

// ── Lesson 7: RMSNorm (γ = 1) ───────────────────────────────────────────────

const EPS_RMS = 1e-6;

// #region rms-norm-v1
export function rmsNormV1(x: Matrix): number[][] {
  return x.map((row) => {
    const mean = row.reduce((s, v) => s + v, 0) / row.length;
    const rms = Math.sqrt(row.reduce((s, v) => s + (v - mean) ** 2, 0) / row.length + EPS_RMS);
    return row.map((v) => v / rms);
  });
}
// #endregion

// #region rms-norm-v2
export function rmsNormV2(x: Matrix): number[][] {
  return x.map((row) => {
    const meanSquare = row.reduce((s, v) => s + v * v, 0) / row.length + EPS_RMS;
    return row.map((v) => v / meanSquare);
  });
}
// #endregion

// #region rms-norm-v3
export function rmsNormV3(x: Matrix): number[][] {
  return x.map((row) => {
    const rms = Math.sqrt(row.reduce((s, v) => s + v * v, 0) / row.length + EPS_RMS);
    return row.map((v) => v / rms);
  });
}
// #endregion

// ── Lessons 8–10: blocks (attention, LayerNorm and the FFN from the library) ─

const add = (a: Matrix, b: Matrix) => a.map((row, i) => row.map((v, j) => v + (b[i]?.[j] ?? 0)));
const mha = (x: Matrix) => multiHeadAttention(x, BLOCK_ATTENTION, BLOCK_CONFIG).output;
const ln = (x: Matrix) => layerNorm(x).output;
const ffn = (x: Matrix) => feedForward(x, BLOCK_FFN, "relu").output;

// #region pre-ln-v1
export function preLnV1(x: Matrix): number[][] {
  const h = add(x, mha(ln(x)));
  return add(h, ffn(ln(h)));
}
// #endregion

// #region pre-ln-v2
export function preLnV2(x: Matrix): number[][] {
  const normed = ln(x);
  const h = add(normed, mha(normed));
  return add(h, ffn(ln(h)));
}
// #endregion

// #region pre-ln-v3
export function preLnV3(x: Matrix): number[][] {
  const h = add(x, mha(ln(x)));
  return ffn(ln(h));
}
// #endregion

// #region post-ln-v1
export function postLnV1(x: Matrix): number[][] {
  const h = add(x, mha(ln(x)));
  return add(h, ffn(ln(h)));
}
// #endregion

// #region post-ln-v2
export function postLnV2(x: Matrix): number[][] {
  const h = ln(add(x, mha(x)));
  return ln(add(h, ffn(h)));
}
// #endregion

// #region post-ln-v3
export function postLnV3(x: Matrix): number[][] {
  const h = add(x, mha(x));
  return ln(add(h, ffn(h)));
}
// #endregion

// #region stack-v1
export function stackV1(x: Matrix, layers: number): number[][] {
  let out: number[][] = x.map((row) => [...row]);
  for (let i = 0; i < layers; i++) out = preLnV1(x);
  return ln(out);
}
// #endregion

// #region stack-v2
export function stackV2(x: Matrix, layers: number): number[][] {
  let out: number[][] = x.map((row) => [...row]);
  for (let i = 0; i < layers; i++) out = ln(preLnV1(out));
  return out;
}
// #endregion

// #region stack-v3
export function stackV3(x: Matrix, layers: number): number[][] {
  let out: number[][] = x.map((row) => [...row]);
  for (let i = 0; i < layers; i++) out = preLnV1(out);
  return ln(out);
}
// #endregion

// ── Lesson 11: parameters of one block ──────────────────────────────────────

// #region block-params-v1
export function blockParamsV1(d: number, dFf: number, swiglu: boolean, rms: boolean): number {
  const attention = 4 * d * d + 4 * d;
  const ffn = swiglu ? 3 * d * dFf : 2 * d * dFf + dFf + d;
  const norms = 2 * (rms ? d : 2 * d);
  return attention + ffn + norms;
}
// #endregion

// #region block-params-v2
export function blockParamsV2(d: number, dFf: number, swiglu: boolean, rms: boolean): number {
  const attention = 4 * d * d + 4 * d;
  const ffn = swiglu ? 3 * d * dFf : 2 * d * dFf + dFf + d;
  return attention + ffn + (rms ? 0 : 0);
}
// #endregion

// #region block-params-v3
export function blockParamsV3(d: number, dFf: number, swiglu: boolean, rms: boolean): number {
  const attention = 4 * d * d + 4 * d;
  const ffn = 2 * d * dFf + (swiglu ? 0 : dFf + d);
  const norms = 2 * (rms ? d : 2 * d);
  return attention + ffn + norms;
}
// #endregion

// ── Lesson 12: a numerically safe LayerNorm row ─────────────────────────────

// #region safe-norm-v1
export function safeNormV1(row: readonly number[]): number[] {
  const mean = row.reduce((s, v) => s + v, 0) / row.length;
  const std = Math.sqrt(row.reduce((s, v) => s + (v - mean) ** 2, 0) / row.length);
  return row.map((v) => (v - mean) / std);
}
// #endregion

// #region safe-norm-v2
export function safeNormV2(row: readonly number[]): number[] {
  const mean = row.reduce((s, v) => s + v, 0) / row.length;
  const variance = row.reduce((s, v) => s + (v - mean) ** 2, 0) / row.length;
  return row.map((v) => (v - mean) / Math.sqrt(variance + EPS));
}
// #endregion

// #region safe-norm-v3
export function safeNormV3(row: readonly number[]): number[] {
  const mean = row.reduce((s, v) => s + v, 0) / row.length;
  const std = Math.sqrt(row.reduce((s, v) => s + (v - mean) ** 2, 0) / row.length);
  return row.map((v) => (v - mean) / std + EPS);
}
// #endregion
