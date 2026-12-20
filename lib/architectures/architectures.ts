/**
 * Simplified, educational forward passes of the three Transformer families, assembled from the
 * tested attention (Module 05) and block (Module 06) functions:
 *
 *   encoder-only (BERT-style)     tokens → embeddings + positions → N bidirectional blocks → (MLM head)
 *   decoder-only (GPT-style)      tokens → embeddings + positions → N causal blocks → final norm → LM head
 *   encoder-decoder (original/T5) source → encoder;  target → N decoder layers, each with causal
 *                                 self-attention, CROSS-attention to the encoder output, and an FFN → LM head
 *
 * Cross-attention takes its queries from the decoder states and its keys and values from the
 * encoder states, so the source and target lengths may differ. A GPT-style decoder-only block has no
 * cross-attention: there is no encoder to attend to. Inference only (no dropout, no training).
 * References: Vaswani et al. (2017); Devlin et al. (2019) BERT; Radford et al. (2018, 2019) GPT;
 * Raffel et al. (2020) T5; Touvron et al. (2023) LLaMA.
 */
import type { Matrix, Vector } from "../embeddings/vector-math";
import { AttentionError } from "../attention/errors";
import { combineMasks, createCausalMask, createPaddingMask } from "../attention/masks";
import { assertMultiHeadWeights, concatenateHeads, multiHeadAttention, splitHeads, validateMultiHeadConfig, type MultiHeadConfig, type MultiHeadResult, type MultiHeadWeights } from "../attention/multi-head";
import { linearProjection } from "../attention/projection";
import { scaledDotProductAttention } from "../attention/scaled-dot-product";
import type { AttentionResult } from "../attention/types";
import { assertMatrix, assertSequenceLength } from "../attention/validate";
import { createPositionalEncodingMatrix } from "../positional/sinusoidal";
import { addResidual } from "../transformer/layers";
import { applyFeedForward, applyNorm, transformerBlock, type Arrangement, type FeedForwardLayer, type NormLayer, type TransformerBlockParams, type TransformerBlockResult } from "../transformer/block";
import type { NormResult, FeedForwardResult } from "../transformer/layers";

// #region masks
/** Encoder self-attention: every token sees every real token (bidirectional); padding keys are blocked. */
export function encoderMask(realTokens: readonly boolean[]): boolean[][] {
  assertSequenceLength(realTokens.length, "The source");
  return createPaddingMask(realTokens, realTokens.length);
}

/** Decoder self-attention: token i sees keys j ≤ i (causal), and never padding keys. */
export function decoderMask(realTokens: readonly boolean[]): boolean[][] {
  assertSequenceLength(realTokens.length, "The target");
  return combineMasks(createCausalMask(realTokens.length), createPaddingMask(realTokens, realTokens.length));
}

/** Cross-attention: every target position may see every real SOURCE token. [n_target × n_source]. */
export function crossMask(targetLength: number, sourceRealTokens: readonly boolean[]): boolean[][] {
  assertSequenceLength(targetLength, "The target");
  return createPaddingMask(sourceRealTokens, targetLength);
}
// #endregion

// #region cross-attention
export interface CrossAttentionResult {
  /** Q = decoder · Wq [n_t × h·d_k]; K, V = encoder · Wk, Wv [n_s × h·d_k], [n_s × h·d_v]. */
  query: number[][];
  key: number[][];
  value: number[][];
  /** Each head's attention: scores and weights are [n_t × n_s]. */
  heads: AttentionResult[];
  concatenated: number[][];
  output: number[][];
}

/**
 * Multi-head CROSS-attention: queries from the decoder states [n_t, d_model], keys and values from
 * the encoder states [n_s, d_model]. Each head is scaledDotProductAttention on its slices; the mask
 * is [n_t, n_s] (usually only source padding). Output [n_t, d_model].
 */
export function crossAttention(decoderStates: Matrix, encoderStates: Matrix, weights: MultiHeadWeights, config: MultiHeadConfig, mask?: readonly (readonly boolean[])[]): CrossAttentionResult {
  const resolved = validateMultiHeadConfig(config);
  assertMultiHeadWeights(weights, resolved);
  const target = assertMatrix(decoderStates, "The decoder states");
  const source = assertMatrix(encoderStates, "The encoder states");
  if (target.columns !== resolved.dModel || source.columns !== resolved.dModel) {
    throw new AttentionError("shape-mismatch", `Decoder and encoder states must both have d_model = ${resolved.dModel} values per token.`);
  }
  const query = linearProjection(decoderStates, weights.wq, weights.bq); //   from the decoder
  const key = linearProjection(encoderStates, weights.wk, weights.bk); //     from the encoder
  const value = linearProjection(encoderStates, weights.wv, weights.bv); //   from the encoder
  const qs = splitHeads(query, resolved.heads);
  const ks = splitHeads(key, resolved.heads);
  const vs = splitHeads(value, resolved.heads);
  const heads = qs.map((q, h) => scaledDotProductAttention(q, ks[h] ?? [], vs[h] ?? [], mask ? { mask } : {}));
  const concatenated = concatenateHeads(heads.map((head) => head.output));
  return { query, key, value, heads, concatenated, output: linearProjection(concatenated, weights.wo, weights.bo) };
}
// #endregion

// #region decoder-layer
/** The weights of one encoder-decoder DECODER layer: three sub-layers, three norms. */
export interface DecoderLayerParams {
  selfAttention: { weights: MultiHeadWeights; config: MultiHeadConfig };
  crossAttention: { weights: MultiHeadWeights; config: MultiHeadConfig };
  ffn: FeedForwardLayer;
  norm1: NormLayer;
  norm2: NormLayer;
  norm3: NormLayer;
}

export interface DecoderLayerResult {
  /** After the causal self-attention sub-layer. */
  afterSelf: number[][];
  self: MultiHeadResult;
  /** After the cross-attention sub-layer. */
  afterCross: number[][];
  cross: CrossAttentionResult;
  ffn: FeedForwardResult;
  norms: NormResult[];
  output: number[][];
}

/**
 * One decoder layer of the ORIGINAL (encoder-decoder) Transformer:
 *   Post-LN: a = N₁(y + SelfAttn(y)),  b = N₂(a + CrossAttn(a, memory)),  out = N₃(b + FFN(b))
 *   Pre-LN:  a = y + SelfAttn(N₁(y)),  b = a + CrossAttn(N₂(a), memory),  out = b + FFN(N₃(b))
 * Self-attention is causal over the target; cross-attention reads the encoder output (memory).
 */
export function decoderLayer(target: Matrix, memory: Matrix, params: DecoderLayerParams, arrangement: Arrangement, masks: { self: readonly (readonly boolean[])[]; cross: readonly (readonly boolean[])[] }): DecoderLayerResult {
  assertMatrix(target, "The target states");
  const selfAttend = (m: Matrix) => multiHeadAttention(m, params.selfAttention.weights, params.selfAttention.config, { mask: masks.self });
  const norms: NormResult[] = [];
  const norm = (m: Matrix, layer: NormLayer) => {
    const result = applyNorm(m, layer);
    norms.push(result);
    return result.output;
  };
  if (arrangement === "pre") {
    const self = selfAttend(norm(target, params.norm1));
    const afterSelf = addResidual(target, self.output);
    const cross = crossAttention(norm(afterSelf, params.norm2), memory, params.crossAttention.weights, params.crossAttention.config, masks.cross);
    const afterCross = addResidual(afterSelf, cross.output);
    const ffn = applyFeedForward(norm(afterCross, params.norm3), params.ffn);
    return { afterSelf, self, afterCross, cross, ffn, norms, output: addResidual(afterCross, ffn.output) };
  }
  const self = selfAttend(target);
  const afterSelf = norm(addResidual(target, self.output), params.norm1);
  const cross = crossAttention(afterSelf, memory, params.crossAttention.weights, params.crossAttention.config, masks.cross);
  const afterCross = norm(addResidual(afterSelf, cross.output), params.norm2);
  const ffn = applyFeedForward(afterCross, params.ffn);
  return { afterSelf, self, afterCross, cross, ffn, norms, output: norm(addResidual(afterCross, ffn.output), params.norm3) };
}
// #endregion

// #region model-types
export interface EmbeddingWeights {
  /** One row per vocabulary entry: [V, d_model]. */
  table: Matrix;
}

export interface ArchitectureModel {
  embeddings: EmbeddingWeights;
  /** Encoder blocks (encoder-only and encoder-decoder). */
  encoder: readonly TransformerBlockParams[];
  /** Decoder-only blocks (GPT-style: causal self-attention + FFN, no cross-attention). */
  decoderOnly: readonly TransformerBlockParams[];
  /** Encoder-decoder decoder layers (self-attention + cross-attention + FFN). */
  decoder: readonly DecoderLayerParams[];
  finalNorm: NormLayer;
  /** LM head [d_model, V]; omitted = tied to the embedding table (logits = h · Eᵀ). */
  outputWeights?: Matrix;
  arrangement: Arrangement;
}
// #endregion

// #region describe-model
export interface ModelSummary {
  dModel: number;
  vocabSize: number;
  heads: number;
  encoderLayers: number;
  decoderOnlyLayers: number;
  decoderLayers: number;
  tied: boolean;
}

/** Checks that every part of a model agrees on d_model (and the head on V) before anything runs. */
export function describeModel(model: ArchitectureModel): ModelSummary {
  const table = assertMatrix(model.embeddings.table, "The embedding table");
  const dModel = table.columns;
  let heads = 0;
  const check = (config: MultiHeadConfig, where: string) => {
    if (config.dModel !== dModel) throw new AttentionError("shape-mismatch", `${where} expects d_model = ${config.dModel}, but the embeddings have ${dModel}.`);
    heads = validateMultiHeadConfig(config).heads;
  };
  model.encoder.forEach((b, i) => check(b.attention.config, `Encoder block ${i + 1}`));
  model.decoderOnly.forEach((b, i) => check(b.attention.config, `Decoder-only block ${i + 1}`));
  model.decoder.forEach((l, i) => {
    check(l.selfAttention.config, `Decoder layer ${i + 1} (self-attention)`);
    check(l.crossAttention.config, `Decoder layer ${i + 1} (cross-attention)`);
  });
  if (model.arrangement !== "pre" && model.arrangement !== "post") throw new AttentionError("invalid-dimension", "The arrangement must be \"pre\" or \"post\".");
  if (model.outputWeights) {
    const head = assertMatrix(model.outputWeights, "The LM head");
    if (head.rows !== dModel || head.columns !== table.rows) throw new AttentionError("shape-mismatch", `The LM head must be [${dModel} × ${table.rows}], not [${head.rows} × ${head.columns}].`);
  }
  return { dModel, vocabSize: table.rows, heads, encoderLayers: model.encoder.length, decoderOnlyLayers: model.decoderOnly.length, decoderLayers: model.decoder.length, tied: !model.outputWeights };
}
// #endregion

// #region embed-tokens
/** Token ids → rows of the embedding table, plus sinusoidal positions (added once). [n, d_model]. */
export function embedTokens(ids: readonly number[], embeddings: EmbeddingWeights): number[][] {
  const table = assertMatrix(embeddings.table, "The embedding table");
  assertSequenceLength(ids.length, "The token ids");
  for (const id of ids) {
    if (!Number.isInteger(id) || id < 0 || id >= table.rows) throw new AttentionError("shape-mismatch", `Token id ${id} is not in the vocabulary of ${table.rows} entries.`);
  }
  const positions = createPositionalEncodingMatrix(ids.length, table.columns);
  return ids.map((id, p) => (embeddings.table[id] ?? []).map((v, j) => v + (positions[p]?.[j] ?? 0)));
}
// #endregion

// #region vocabulary-projection
/** Hidden states [n, d_model] → logits [n, V]: h·W_vocab (+ b), or h·Eᵀ when the head is tied to the embeddings. */
export function vocabularyProjection(hidden: Matrix, model: Pick<ArchitectureModel, "embeddings" | "outputWeights">, bias?: Vector): number[][] {
  const weights = model.outputWeights ?? (model.embeddings.table[0] ?? []).map((_, j) => model.embeddings.table.map((row) => row[j] ?? 0)); // Eᵀ [d, V]
  return linearProjection(hidden, weights, bias);
}
// #endregion

export interface StackRun {
  input: number[][];
  layers: number[][][];
  output: number[][];
}

// #region encoder-forward
/** Encoder-only (BERT-style): bidirectional self-attention over real tokens, then (Pre-LN) a final norm. */
export function encoderForward(ids: readonly number[], realTokens: readonly boolean[], model: ArchitectureModel): StackRun & { blocks: TransformerBlockResult[]; mask: boolean[][] } {
  if (realTokens.length !== ids.length) throw new AttentionError("invalid-mask", `Give one padding flag per token (${ids.length}), not ${realTokens.length}.`);
  const mask = encoderMask(realTokens);
  const input = embedTokens(ids, model.embeddings);
  const blocks: TransformerBlockResult[] = [];
  let stream: number[][] = input;
  for (const params of model.encoder) {
    const block = transformerBlock(stream, params, model.arrangement, { mask });
    blocks.push(block);
    stream = block.output;
  }
  const output = model.arrangement === "pre" ? applyNorm(stream, model.finalNorm).output : stream;
  return { input, layers: blocks.map((b) => b.output), output, blocks, mask };
}
// #endregion

// #region decoder-only-forward
/** Decoder-only (GPT-style): causal self-attention blocks, final norm, LM head. No cross-attention. */
export function decoderOnlyForward(ids: readonly number[], model: ArchitectureModel): StackRun & { blocks: TransformerBlockResult[]; logits: number[][]; mask: boolean[][] } {
  const mask = decoderMask(ids.map(() => true));
  const input = embedTokens(ids, model.embeddings);
  const blocks: TransformerBlockResult[] = [];
  let stream: number[][] = input;
  for (const params of model.decoderOnly) {
    const block = transformerBlock(stream, params, model.arrangement, { mask });
    blocks.push(block);
    stream = block.output;
  }
  const output = model.arrangement === "pre" ? applyNorm(stream, model.finalNorm).output : stream;
  return { input, layers: blocks.map((b) => b.output), output, blocks, logits: vocabularyProjection(output, model), mask };
}
// #endregion

// #region encoder-decoder-forward
/**
 * Encoder-decoder (original Transformer, T5): encode the source once, then run every decoder layer
 * on the target with causal self-attention and cross-attention to the encoder output. Source and
 * target lengths may differ. During training the target is the shifted reference (teacher forcing).
 */
export function encoderDecoderForward(sourceIds: readonly number[], sourceReal: readonly boolean[], targetIds: readonly number[], model: ArchitectureModel) {
  const encoder = encoderForward(sourceIds, sourceReal, model);
  const selfMask = decoderMask(targetIds.map(() => true));
  const cross = crossMask(targetIds.length, sourceReal);
  const input = embedTokens(targetIds, model.embeddings);
  const layers: DecoderLayerResult[] = [];
  let stream: number[][] = input;
  for (const params of model.decoder) {
    const layer = decoderLayer(stream, encoder.output, params, model.arrangement, { self: selfMask, cross });
    layers.push(layer);
    stream = layer.output;
  }
  const output = model.arrangement === "pre" ? applyNorm(stream, model.finalNorm).output : stream;
  return { encoder, input, layers, output, logits: vocabularyProjection(output, model), masks: { self: selfMask, cross } };
}
// #endregion
