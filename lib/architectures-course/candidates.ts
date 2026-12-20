/**
 * Candidate implementations for the Transformer Architectures Implement exercises. Exactly one
 * candidate per exercise is correct; the others contain realistic bugs. Each `// #region` is shown
 * on the page and is the code that runs. Steps taught in other lessons (attention, blocks, norms)
 * call the tested library, so the three versions differ only in the step being taught. Every
 * candidate runs on the synthetic model of content/transformer-architectures/model-data.ts.
 */
import { MODEL } from "../../content/transformer-architectures/model-data";
import { multiHeadAttention } from "../attention/multi-head";
import { linearProjection } from "../attention/projection";
import { scaledDotProductAttention } from "../attention/scaled-dot-product";
import { createPositionalEncodingMatrix } from "../positional/sinusoidal";
import { applyFeedForward, applyNorm, transformerBlock } from "../transformer/block";
import { addResidual } from "../transformer/layers";
import { crossAttention, crossMask, decoderLayer, decoderMask, embedTokens, encoderForward, encoderMask, vocabularyProjection, type DecoderLayerParams } from "../architectures/architectures";

type Matrix = readonly (readonly number[])[];

const firstDecoderLayer = (): DecoderLayerParams => {
  const layer = MODEL.decoder[0];
  if (!layer) throw new Error("The model has no decoder layers.");
  return layer;
};

// ── Lesson 1: token embeddings plus positions ──────────────────────────────

// #region embed-v1
export function embedV1(ids: readonly number[], table: Matrix): number[][] {
  const positions = createPositionalEncodingMatrix(ids.length, table[0]?.length ?? 0);
  return ids.map((id, p) => (table[id] ?? []).map((v, j) => v + (positions[p]?.[j] ?? 0)));
}
// #endregion

// #region embed-v2
export function embedV2(ids: readonly number[], table: Matrix): number[][] {
  const positions = createPositionalEncodingMatrix(table.length, table[0]?.length ?? 0);
  return ids.map((id) => (table[id] ?? []).map((v, j) => v + (positions[id]?.[j] ?? 0)));
}
// #endregion

// #region embed-v3
export function embedV3(ids: readonly number[], table: Matrix): number[][] {
  return ids.map((id) => (table[id] ?? []).map((v) => v));
}
// #endregion

// ── Lesson 2: the encoder's padding mask ───────────────────────────────────

// #region encoder-mask-v1
export function encoderMaskV1(real: readonly boolean[]): boolean[][] {
  return real.map((isReal) => real.map(() => isReal));
}
// #endregion

// #region encoder-mask-v2
export function encoderMaskV2(real: readonly boolean[]): boolean[][] {
  return real.map(() => real.map((isReal) => isReal));
}
// #endregion

// #region encoder-mask-v3
export function encoderMaskV3(real: readonly boolean[]): boolean[][] {
  return real.map((_, i) => real.map((isReal, j) => isReal && j <= i));
}
// #endregion

// ── Lesson 3: the decoder's causal mask ────────────────────────────────────

// #region decoder-mask-v1
export function decoderMaskV1(real: readonly boolean[]): boolean[][] {
  return real.map((_, i) => real.map((isReal, j) => isReal && j < i));
}
// #endregion

// #region decoder-mask-v2
export function decoderMaskV2(real: readonly boolean[]): boolean[][] {
  return real.map((_, i) => real.map((isReal, j) => isReal && j >= i));
}
// #endregion

// #region decoder-mask-v3
export function decoderMaskV3(real: readonly boolean[]): boolean[][] {
  return real.map((_, i) => real.map((isReal, j) => isReal && j <= i));
}
// #endregion

// ── Lesson 4: one cross-attention head ─────────────────────────────────────

// #region cross-head-v1
export function crossHeadV1(decoder: Matrix, encoder: Matrix, wq: Matrix, wk: Matrix, wv: Matrix): number[][] {
  const q = linearProjection(decoder, wq);
  const k = linearProjection(encoder, wk);
  const v = linearProjection(encoder, wv);
  return scaledDotProductAttention(q, k, v).output;
}
// #endregion

// #region cross-head-v2
export function crossHeadV2(decoder: Matrix, encoder: Matrix, wq: Matrix, wk: Matrix, wv: Matrix): number[][] {
  const states = decoder.length > 0 ? decoder : encoder;
  const q = linearProjection(decoder, wq);
  const k = linearProjection(states, wk);
  const v = linearProjection(states, wv);
  return scaledDotProductAttention(q, k, v).output;
}
// #endregion

// #region cross-head-v3
export function crossHeadV3(decoder: Matrix, encoder: Matrix, wq: Matrix, wk: Matrix, wv: Matrix): number[][] {
  const q = linearProjection(encoder, wq);
  const k = linearProjection(decoder, wk);
  const v = linearProjection(decoder, wv);
  return scaledDotProductAttention(q, k, v).output;
}
// #endregion

// ── Lesson 5: the encoder stack ────────────────────────────────────────────

// #region encoder-stack-v1
export function encoderStackV1(x: Matrix, real: readonly boolean[]): number[][] {
  const mask = encoderMask(real);
  let stream: Matrix = x;
  for (const params of MODEL.encoder) stream = transformerBlock(x, params, "pre", { mask }).output;
  return applyNorm(stream, MODEL.finalNorm).output;
}
// #endregion

// #region encoder-stack-v2
export function encoderStackV2(x: Matrix, real: readonly boolean[]): number[][] {
  const mask = encoderMask(real);
  let stream: Matrix = x;
  for (const params of MODEL.encoder) stream = transformerBlock(stream, params, "pre", { mask }).output;
  return applyNorm(stream, MODEL.finalNorm).output;
}
// #endregion

// #region encoder-stack-v3
export function encoderStackV3(x: Matrix, real: readonly boolean[]): number[][] {
  const mask = decoderMask(real);
  let stream: Matrix = x;
  for (const params of MODEL.encoder) stream = transformerBlock(stream, params, "pre", { mask }).output;
  return applyNorm(stream, MODEL.finalNorm).output;
}
// #endregion

// ── Lesson 6: the decoder-only stack ───────────────────────────────────────

// #region decoder-only-v1
export function decoderOnlyV1(x: Matrix): number[][] {
  let stream: Matrix = x;
  for (const params of MODEL.decoderOnly) stream = transformerBlock(stream, params, "pre").output;
  return applyNorm(stream, MODEL.finalNorm).output;
}
// #endregion

// #region decoder-only-v2
export function decoderOnlyV2(x: Matrix): number[][] {
  const mask = decoderMask(x.map(() => true));
  let stream: Matrix = x;
  for (const params of MODEL.decoderOnly) stream = transformerBlock(stream, params, "pre", { mask }).output;
  return stream.map((row) => [...row]);
}
// #endregion

// #region decoder-only-v3
export function decoderOnlyV3(x: Matrix): number[][] {
  const mask = decoderMask(x.map(() => true));
  let stream: Matrix = x;
  for (const params of MODEL.decoderOnly) stream = transformerBlock(stream, params, "pre", { mask }).output;
  return applyNorm(stream, MODEL.finalNorm).output;
}
// #endregion

// ── Lesson 7: one encoder-decoder decoder layer (Pre-LN) ───────────────────

// #region decoder-layer-v1
export function decoderLayerV1(y: Matrix, memory: Matrix, sourceReal: readonly boolean[]): number[][] {
  const p = firstDecoderLayer();
  const self = multiHeadAttention(applyNorm(y, p.norm1).output, p.selfAttention.weights, p.selfAttention.config, { mask: decoderMask(y.map(() => true)) });
  const a = addResidual(y, self.output);
  const cross = crossAttention(applyNorm(a, p.norm2).output, memory, p.crossAttention.weights, p.crossAttention.config, crossMask(y.length, sourceReal));
  const b = addResidual(a, cross.output);
  return addResidual(b, applyFeedForward(applyNorm(b, p.norm3).output, p.ffn).output);
}
// #endregion

// #region decoder-layer-v2
export function decoderLayerV2(y: Matrix, memory: Matrix, sourceReal: readonly boolean[]): number[][] {
  const p = firstDecoderLayer();
  const self = multiHeadAttention(applyNorm(y, p.norm1).output, p.selfAttention.weights, p.selfAttention.config, { mask: decoderMask(y.map(() => true)) });
  const a = addResidual(y, self.output);
  const cross = crossAttention(applyNorm(a, p.norm2).output, memory, p.crossAttention.weights, p.crossAttention.config, crossMask(y.length, sourceReal));
  const b = cross.output;
  return addResidual(b, applyFeedForward(applyNorm(b, p.norm3).output, p.ffn).output);
}
// #endregion

// #region decoder-layer-v3
export function decoderLayerV3(y: Matrix, memory: Matrix, sourceReal: readonly boolean[]): number[][] {
  const p = firstDecoderLayer();
  const cross = crossAttention(applyNorm(y, p.norm1).output, memory, p.crossAttention.weights, p.crossAttention.config, crossMask(y.length, sourceReal));
  const a = addResidual(y, cross.output);
  const self = multiHeadAttention(applyNorm(a, p.norm2).output, p.selfAttention.weights, p.selfAttention.config, { mask: decoderMask(y.map(() => true)) });
  const b = addResidual(a, self.output);
  return addResidual(b, applyFeedForward(applyNorm(b, p.norm3).output, p.ffn).output);
}
// #endregion

// ── Lesson 8: the complete encoder-decoder forward pass ────────────────────

// #region encoder-decoder-v1
export function encoderDecoderV1(sourceIds: readonly number[], sourceReal: readonly boolean[], targetIds: readonly number[]): number[][] {
  const memory = embedTokens(sourceIds, MODEL.embeddings);
  const self = decoderMask(targetIds.map(() => true));
  const cross = crossMask(targetIds.length, sourceReal);
  let stream: Matrix = embedTokens(targetIds, MODEL.embeddings);
  for (const params of MODEL.decoder) stream = decoderLayer(stream, memory, params, "pre", { self, cross }).output;
  return vocabularyProjection(applyNorm(stream, MODEL.finalNorm).output, MODEL);
}
// #endregion

// #region encoder-decoder-v2
export function encoderDecoderV2(sourceIds: readonly number[], sourceReal: readonly boolean[], targetIds: readonly number[]): number[][] {
  const memory = encoderForward(sourceIds, sourceReal, MODEL).output;
  const self = decoderMask(targetIds.map(() => true));
  const cross = crossMask(targetIds.length, sourceReal);
  let stream: Matrix = embedTokens(targetIds, MODEL.embeddings);
  for (const params of MODEL.decoder) stream = decoderLayer(stream, memory, params, "pre", { self, cross }).output;
  return vocabularyProjection(applyNorm(stream, MODEL.finalNorm).output, MODEL);
}
// #endregion

// #region encoder-decoder-v3
export function encoderDecoderV3(sourceIds: readonly number[], sourceReal: readonly boolean[], targetIds: readonly number[]): number[][] {
  const memory = encoderForward(sourceIds, sourceReal, MODEL).output;
  const self = decoderMask(targetIds.map(() => true));
  const cross = crossMask(targetIds.length, sourceIds.map(() => true));
  let stream: Matrix = embedTokens(targetIds, MODEL.embeddings);
  for (const params of MODEL.decoder) stream = decoderLayer(stream, memory, params, "pre", { self, cross }).output;
  return vocabularyProjection(applyNorm(stream, MODEL.finalNorm).output, MODEL);
}
// #endregion

// ── Lesson 9: predicting the next token with a tied head ───────────────────

// #region predict-next-v1
export function predictNextV1(hidden: Matrix, table: Matrix): number {
  const state = hidden[0] ?? [];
  const logits = table.map((embedding) => embedding.reduce((sum, e, j) => sum + e * (state[j] ?? 0), 0));
  return logits.indexOf(Math.max(...logits));
}
// #endregion

// #region predict-next-v2
export function predictNextV2(hidden: Matrix, table: Matrix): number {
  const state = hidden[hidden.length - 1] ?? [];
  const logits = table.map((embedding) => embedding.reduce((sum, e, j) => sum + e * (state[j] ?? 0), 0));
  return Math.max(...logits);
}
// #endregion

// #region predict-next-v3
export function predictNextV3(hidden: Matrix, table: Matrix): number {
  const state = hidden[hidden.length - 1] ?? [];
  const logits = table.map((embedding) => embedding.reduce((sum, e, j) => sum + e * (state[j] ?? 0), 0));
  return logits.indexOf(Math.max(...logits));
}
// #endregion

// ── Lesson 10: parameters of one encoder-decoder decoder layer ─────────────

// #region decoder-layer-params-v1
export function decoderLayerParamsV1(d: number, dFf: number): number {
  const attention = 4 * d * d + 4 * d; //       W_Q, W_K, W_V, W_O and their biases
  const ffn = d * dFf + dFf + dFf * d + d; //   W₁, b₁, W₂, b₂
  return 2 * attention + ffn + 3 * (2 * d); // self + cross, FFN, three LayerNorms (γ, β)
}
// #endregion

// #region decoder-layer-params-v2
export function decoderLayerParamsV2(d: number, dFf: number): number {
  const attention = 4 * d * d + 4 * d;
  const ffn = d * dFf + dFf + dFf * d + d;
  return attention + ffn + 3 * (2 * d);
}
// #endregion

// #region decoder-layer-params-v3
export function decoderLayerParamsV3(d: number, dFf: number): number {
  const attention = 4 * d * d + 4 * d;
  const ffn = d * dFf + dFf + dFf * d + d;
  return 2 * attention + ffn + 2 * (2 * d);
}
// #endregion
