/**
 * A Transformer block: multi-head self-attention and a feed-forward network, each wrapped in a
 * residual connection and a normalisation. Two arrangements:
 *
 *   Post-LN (original Transformer, Vaswani et al. 2017):
 *     h = Norm₁(x + MHA(x))            y = Norm₂(h + FFN(h))
 *   Pre-LN (GPT-2 onwards, most modern LLMs):
 *     h = x + MHA(Norm₁(x))            y = h + FFN(Norm₂(h))
 *
 * Pre-LN keeps an un-normalised “residual stream” x → h → y; a stack of Pre-LN blocks therefore
 * usually ends with one final normalisation. Shapes never change: [n, d_model] in and out.
 * Positions are added (or RoPE configured) by the caller; dropout is off (inference).
 * Reference: Xiong et al., “On Layer Normalization in the Transformer Architecture” (2020).
 */
import type { Matrix } from "../embeddings/vector-math";
import { AttentionError } from "../attention/errors";
import { multiHeadAttention, type MultiHeadConfig, type MultiHeadOptions, type MultiHeadResult, type MultiHeadWeights } from "../attention/multi-head";
import { assertMatrix, assertSequenceLength } from "../attention/validate";
import type { ActivationName } from "./activations";
import { addResidual, feedForward, layerNorm, rmsNorm, swiGlu, type FeedForwardResult, type FeedForwardWeights, type LayerNormParams, type NormResult, type RmsNormParams, type SwiGluWeights } from "./layers";

// #region block-types
export type NormKind = "layer" | "rms";
export type Arrangement = "pre" | "post";

/** A normalisation layer: LayerNorm (γ, β) or RMSNorm (γ only). */
export type NormLayer = { kind: "layer"; params?: LayerNormParams } | { kind: "rms"; params?: RmsNormParams };

/** A feed-forward network: standard with an activation, or SwiGLU. */
export type FeedForwardLayer = { kind: "standard"; activation: ActivationName; weights: FeedForwardWeights } | { kind: "swiglu"; weights: SwiGluWeights };

export interface TransformerBlockParams {
  attention: { weights: MultiHeadWeights; config: MultiHeadConfig };
  norm1: NormLayer;
  ffn: FeedForwardLayer;
  norm2: NormLayer;
}

export interface TransformerBlockResult {
  arrangement: Arrangement;
  input: number[][];
  /** Pre-LN: Norm₁(x), the attention input. Post-LN: null (attention reads x). */
  norm1: NormResult | null;
  attention: MultiHeadResult;
  /** x + MHA(·): the first residual sum. */
  residual1: number[][];
  /** Post-LN: Norm₁(residual1). Pre-LN: null. */
  postNorm1: NormResult | null;
  /** h: the stream after the attention sub-layer (residual1 in Pre-LN, postNorm1.output in Post-LN). */
  hidden: number[][];
  /** Pre-LN: Norm₂(h), the FFN input. Post-LN: null. */
  norm2: NormResult | null;
  ffn: FeedForwardResult;
  /** h + FFN(·): the second residual sum. */
  residual2: number[][];
  /** Post-LN: Norm₂(residual2). Pre-LN: null. */
  postNorm2: NormResult | null;
  /** y [n, d_model]. */
  output: number[][];
}
// #endregion

// #region apply-norm
export function applyNorm(input: Matrix, norm: NormLayer): NormResult {
  return norm.kind === "layer" ? layerNorm(input, norm.params) : rmsNorm(input, norm.params);
}

export function applyFeedForward(input: Matrix, ffn: FeedForwardLayer): FeedForwardResult {
  return ffn.kind === "standard" ? feedForward(input, ffn.weights, ffn.activation) : swiGlu(input, ffn.weights);
}
// #endregion

// #region transformer-block
/** One block on token rows [n, d_model]. `options` (mask, scale) go to attention unchanged. */
export function transformerBlock(input: Matrix, params: TransformerBlockParams, arrangement: Arrangement, options: MultiHeadOptions = {}): TransformerBlockResult {
  const x = assertMatrix(input, "The block input");
  assertSequenceLength(x.rows, "The block input");
  if (x.columns !== params.attention.config.dModel) {
    throw new AttentionError("shape-mismatch", `Each token must have d_model = ${params.attention.config.dModel} values, not ${x.columns}.`);
  }
  const rows = input.map((row) => [...row]);
  const attend = (m: Matrix) => multiHeadAttention(m, params.attention.weights, params.attention.config, options);

  if (arrangement === "pre") {
    const norm1 = applyNorm(rows, params.norm1); //              Norm₁(x)
    const attention = attend(norm1.output); //                   MHA(Norm₁(x))
    const hidden = addResidual(rows, attention.output); //       h = x + MHA(Norm₁(x))
    const norm2 = applyNorm(hidden, params.norm2); //            Norm₂(h)
    const ffn = applyFeedForward(norm2.output, params.ffn); //   FFN(Norm₂(h))
    const output = addResidual(hidden, ffn.output); //           y = h + FFN(Norm₂(h))
    return { arrangement, input: rows, norm1, attention, residual1: hidden, postNorm1: null, hidden, norm2, ffn, residual2: output, postNorm2: null, output };
  }

  const attention = attend(rows); //                             MHA(x)
  const residual1 = addResidual(rows, attention.output); //      x + MHA(x)
  const postNorm1 = applyNorm(residual1, params.norm1); //       h = Norm₁(x + MHA(x))
  const hidden = postNorm1.output;
  const ffn = applyFeedForward(hidden, params.ffn); //           FFN(h)
  const residual2 = addResidual(hidden, ffn.output); //          h + FFN(h)
  const postNorm2 = applyNorm(residual2, params.norm2); //       y = Norm₂(h + FFN(h))
  return { arrangement, input: rows, norm1: null, attention, residual1, postNorm1, hidden, norm2: null, ffn, residual2, postNorm2, output: postNorm2.output };
}
// #endregion

/** Most blocks a stack may have in this educational library. */
export const MAX_BLOCKS = 12;

export interface TransformerStackResult {
  blocks: TransformerBlockResult[];
  /** The final normalisation (usual after Pre-LN stacks), or null. */
  finalNorm: NormResult | null;
  output: number[][];
}

// #region transformer-stack
/** Blocks applied one after another: block i reads block i − 1's output. Optional final norm. */
export function transformerStack(input: Matrix, blocks: readonly TransformerBlockParams[], arrangement: Arrangement, options: MultiHeadOptions = {}, finalNorm?: NormLayer): TransformerStackResult {
  if (blocks.length < 1 || blocks.length > MAX_BLOCKS) {
    throw new AttentionError("invalid-dimension", `A stack needs 1 to ${MAX_BLOCKS} blocks, not ${blocks.length}.`);
  }
  const results: TransformerBlockResult[] = [];
  let stream: Matrix = input;
  for (const params of blocks) {
    const result = transformerBlock(stream, params, arrangement, options);
    results.push(result);
    stream = result.output;
  }
  const norm = finalNorm ? applyNorm(stream, finalNorm) : null;
  return { blocks: results, finalNorm: norm, output: norm ? norm.output : stream.map((row) => [...row]) };
}
// #endregion
