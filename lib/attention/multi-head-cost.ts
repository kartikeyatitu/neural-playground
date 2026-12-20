/**
 * Simplified multiplication and parameter counts for multi-head attention. The same caveats as
 * complexity.ts apply: these count only the multiplications of the matrix products, not runtime
 * FLOPs or memory (no additions, biases, scaling, softmax exponentials or memory traffic).
 *
 * Configurations are resolved WITHOUT this library's size limits, so the counts can describe
 * full-size models whose matrices this library would refuse to build.
 */
import { type AttentionCost, attentionCost } from "./complexity";
import { AttentionError } from "./errors";
import { type MultiHeadConfig, type ResolvedMultiHeadConfig, resolveMultiHeadConfig } from "./multi-head";

export interface MultiHeadAttentionCost {
  config: ResolvedMultiHeadConfig;
  /** One head's counts (attentionCost with that head's d_k and d_v). */
  perHead: AttentionCost;
  /** All heads' Q, K and V: h · n · d_model · (2·d_k + d_v). */
  projectionMultiplications: number;
  /** All heads' Q·Kᵀ: h · n² · d_k. */
  scoreMultiplications: number;
  /** All heads' A·V: h · n² · d_v. */
  aggregationMultiplications: number;
  /** Score plus aggregation over all heads: h · n² · (d_k + d_v). */
  attentionMultiplications: number;
  /** Concat · W_O: n · (h·d_v) · d_model. Multi-head only. */
  outputProjectionMultiplications: number;
  /** Sum of the projection, attention and output-projection counts. */
  totalMultiplications: number;
  /** One n × n attention matrix per head: h · n² numbers per sequence. */
  attentionMatrixEntries: number;
}

// #region multi-head-attention-cost
/** Simplified multiplication counts for multi-head attention on one sequence (see the notes above). */
export function multiHeadAttentionCost(sequenceLength: number, config: MultiHeadConfig): MultiHeadAttentionCost {
  const resolved = resolveMultiHeadConfig(config);
  const { dModel, heads: h, dK, dV } = resolved;
  const perHead = attentionCost(sequenceLength, dModel, dK, dV);
  const n = sequenceLength;
  const projectionMultiplications = h * perHead.projectionMultiplications;
  const scoreMultiplications = h * perHead.scoreMultiplications;
  const aggregationMultiplications = h * perHead.aggregationMultiplications;
  const attentionMultiplications = scoreMultiplications + aggregationMultiplications;
  const outputProjectionMultiplications = n * h * dV * dModel;
  const totalMultiplications = projectionMultiplications + attentionMultiplications + outputProjectionMultiplications;
  if (!Number.isSafeInteger(totalMultiplications)) {
    throw new AttentionError("too-large", "These sizes give a count too large to represent exactly.");
  }
  return {
    config: resolved,
    perHead,
    projectionMultiplications,
    scoreMultiplications,
    aggregationMultiplications,
    attentionMultiplications,
    outputProjectionMultiplications,
    totalMultiplications,
    attentionMatrixEntries: h * perHead.attentionMatrixEntries,
  };
}
// #endregion

export interface MultiHeadParameterCount {
  /** Wq, Wk, Wv: d_model · h · (2·d_k + d_v). */
  projectionWeights: number;
  /** W_O: h · d_v · d_model. */
  outputWeights: number;
  /** bq, bk, bv, b_O: h · (2·d_k + d_v) + d_model, or 0 without biases. */
  biases: number;
  total: number;
}

// #region multi-head-parameter-count
/**
 * Learned numbers in one multi-head attention layer. Biases are included by default, as in
 * PyTorch's nn.MultiheadAttention (bias=True). With d_k = d_v = d_model / h the weights alone are
 * 4 · d_model², whatever h is: more heads means narrower heads, not more parameters.
 */
export function multiHeadParameterCount(config: MultiHeadConfig, options: { bias?: boolean } = {}): MultiHeadParameterCount {
  const { dModel, heads: h, dK, dV } = resolveMultiHeadConfig(config);
  const projectionWeights = dModel * h * (2 * dK + dV);
  const outputWeights = h * dV * dModel;
  const biases = options.bias === false ? 0 : h * (2 * dK + dV) + dModel;
  const total = projectionWeights + outputWeights + biases;
  if (!Number.isSafeInteger(total)) throw new AttentionError("too-large", "These sizes give a count too large to represent exactly.");
  return { projectionWeights, outputWeights, biases, total };
}
// #endregion

export interface MultiHeadMemoryOptions {
  /** Sequences processed together. Default 1. */
  batch?: number;
  /** Bytes per stored number: 4 for 32-bit floats (default), 2 for 16-bit. */
  bytesPerValue?: number;
  /** Include the biases in the parameter count (default true, as in PyTorch). */
  bias?: boolean;
}

/** Numbers stored by one multi-head attention layer, and the same in bytes. */
export interface MultiHeadMemoryEstimate {
  batch: number;
  bytesPerValue: number;
  /** Learned parameters (multiHeadParameterCount): kept for the whole run. */
  parameterValues: number;
  /** Q, K and V for every head: B · n · h · (2·d_k + d_v). */
  projectionValues: number;
  /** One n × n weight matrix per head and sequence: B · h · n². */
  attentionValues: number;
  /** The concatenated head outputs, B · n · h · d_v, and the layer output, B · n · d_model. */
  outputValues: number;
  /** Activations above added together (not the parameters). */
  activationValues: number;
  /** A decoder's key/value cache per generated token: h · (d_k + d_v) per sequence. */
  kvCacheValuesPerToken: number;
  parameterBytes: number;
  activationBytes: number;
}

// #region multi-head-memory-estimate
/**
 * A simplified memory estimate for one layer on a batch: every number it must store, times the
 * bytes per number. It counts each tensor once. Real frameworks differ: they may keep the raw
 * scores too (doubling the n² term), free tensors early, or never build the n × n matrices at all
 * (fused attention kernels).
 */
export function multiHeadMemoryEstimate(sequenceLength: number, config: MultiHeadConfig, options: MultiHeadMemoryOptions = {}): MultiHeadMemoryEstimate {
  const { dModel, heads: h, dK, dV } = resolveMultiHeadConfig(config);
  const n = sequenceLength;
  const batch = options.batch ?? 1;
  const bytesPerValue = options.bytesPerValue ?? 4;
  for (const [value, name] of [
    [n, "The sequence length"],
    [batch, "The batch size"],
    [bytesPerValue, "The bytes per value"],
  ] as const) {
    if (!Number.isSafeInteger(value) || value < 1) throw new AttentionError("invalid-dimension", `${name} must be a whole number of at least 1, not ${value}.`);
  }
  const parameterValues = multiHeadParameterCount(config, { bias: options.bias !== false }).total;
  const projectionValues = batch * n * h * (2 * dK + dV);
  const attentionValues = batch * h * n * n;
  const outputValues = batch * n * (h * dV + dModel);
  const activationValues = projectionValues + attentionValues + outputValues;
  const parameterBytes = parameterValues * bytesPerValue;
  const activationBytes = activationValues * bytesPerValue;
  if (!Number.isSafeInteger(activationBytes) || !Number.isSafeInteger(parameterBytes)) {
    throw new AttentionError("too-large", "These sizes give a count too large to represent exactly.");
  }
  return {
    batch,
    bytesPerValue,
    parameterValues,
    projectionValues,
    attentionValues,
    outputValues,
    activationValues,
    kvCacheValuesPerToken: h * (dK + dV),
    parameterBytes,
    activationBytes,
  };
}
// #endregion
