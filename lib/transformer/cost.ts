/**
 * Simplified parameter and multiplication counts for Transformer blocks and stacks. As in
 * lib/attention/complexity.ts these count matrix-product multiplications only (not additions,
 * normalisation arithmetic, activations or memory traffic) and are estimates, not measurements.
 * Configurations are resolved without this library's size limits, so full-size models can be described.
 */
import { AttentionError } from "../attention/errors";
import { resolveMultiHeadConfig } from "../attention/multi-head";
import { multiHeadAttentionCost, multiHeadParameterCount } from "../attention/multi-head-cost";
import type { NormKind } from "./block";

// #region block-config
export interface BlockConfig {
  dModel: number;
  heads: number;
  /** FFN hidden width: usually 4·d_model (standard) or about (8/3)·d_model (SwiGLU). */
  dFf: number;
  ffn: "standard" | "swiglu";
  norm: NormKind;
  /** Biases in attention and the standard FFN (SwiGLU never has them). Default true. */
  bias?: boolean;
}

export interface BlockParameterCount {
  attention: number;
  ffn: number;
  norms: number;
  total: number;
}

export interface BlockCost {
  attentionMultiplications: number;
  ffnMultiplications: number;
  totalMultiplications: number;
  /** Share of the multiplications spent in the FFN, 0–1. */
  ffnShare: number;
}
// #endregion

function whole(value: number, name: string): void {
  if (!Number.isSafeInteger(value) || value < 1) throw new AttentionError("invalid-dimension", `${name} must be a whole number of at least 1, not ${value}.`);
}

function safe(value: number): number {
  if (!Number.isSafeInteger(value)) throw new AttentionError("too-large", "These sizes give a count too large to represent exactly.");
  return value;
}

// #region block-parameter-count
/** Learned numbers in one block: attention + FFN + two normalisations. */
export function blockParameterCount(config: BlockConfig): BlockParameterCount {
  const { dModel: d, dFf, heads } = config;
  whole(dFf, "d_ff");
  resolveMultiHeadConfig({ dModel: d, heads });
  const bias = config.bias !== false;
  const attention = multiHeadParameterCount({ dModel: d, heads }, { bias }).total;
  const ffn = config.ffn === "swiglu" ? 3 * d * dFf : 2 * d * dFf + (bias ? dFf + d : 0);
  const norms = 2 * (config.norm === "layer" ? 2 * d : d); // γ and β per LayerNorm, γ per RMSNorm
  return { attention, ffn, norms, total: safe(attention + ffn + norms) };
}
// #endregion

// #region block-cost
/** Multiplications for one block on a sequence of n tokens. */
export function blockCost(sequenceLength: number, config: BlockConfig): BlockCost {
  whole(sequenceLength, "The sequence length");
  whole(config.dFf, "d_ff");
  const { dModel: d, dFf } = config;
  const attentionMultiplications = multiHeadAttentionCost(sequenceLength, { dModel: d, heads: config.heads }).totalMultiplications;
  const ffnMultiplications = safe(sequenceLength * d * dFf * (config.ffn === "swiglu" ? 3 : 2));
  const totalMultiplications = safe(attentionMultiplications + ffnMultiplications);
  return { attentionMultiplications, ffnMultiplications, totalMultiplications, ffnShare: ffnMultiplications / totalMultiplications };
}
// #endregion

// #region stack-estimate
/** A stack of L identical blocks: parameters, multiplications and parameter memory. */
export function stackEstimate(layers: number, sequenceLength: number, config: BlockConfig, bytesPerValue = 4) {
  whole(layers, "The number of blocks");
  whole(bytesPerValue, "The bytes per value");
  const perBlock = blockParameterCount(config);
  const cost = blockCost(sequenceLength, config);
  const finalNorm = config.norm === "layer" ? 2 * config.dModel : config.dModel;
  const parameters = safe(layers * perBlock.total + finalNorm);
  return {
    perBlock,
    parameters,
    multiplications: safe(layers * cost.totalMultiplications),
    parameterBytes: safe(parameters * bytesPerValue),
    /** The residual stream kept between blocks: n · d_model values per block boundary. */
    residualStreamValues: safe((layers + 1) * sequenceLength * config.dModel),
    resolved: resolveMultiHeadConfig({ dModel: config.dModel, heads: config.heads }),
  };
}
// #endregion
