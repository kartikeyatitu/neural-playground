/**
 * Types shared by the attention functions. Shapes use the single-head notation of the lessons:
 *
 *   n = sequence length, d_model = input width, d_k = query/key width, d_v = value width.
 *
 * Inputs are read-only; every function returns new arrays.
 */
import type { Matrix, Vector } from "../embeddings/vector-math";
import type { RopePairing } from "../positional/rope";

export type { Matrix, Vector };

// #region attention-types
/**
 * Which keys each query may attend to, shape [n_queries, n_keys].
 * `true` = this query MAY attend to this key; `false` = blocked.
 *
 * Same meaning as a boolean `attn_mask` in PyTorch's scaled_dot_product_attention ("True indicates
 * that the element should take part in attention"). PyTorch's nn.MultiheadAttention uses the
 * opposite: there, True in `attn_mask` or `key_padding_mask` means "not allowed" / "ignored".
 */
export type AttentionMask = readonly (readonly boolean[])[];

/** One flag per key position, shape [n_keys]: `true` = a real token, `false` = padding. */
export type KeyPaddingMask = readonly boolean[];

/** The learned projections of one attention head. Biases are optional and added to every row. */
export interface ProjectionWeights {
  /** [d_model, d_k] */
  wq: Matrix;
  /** [d_model, d_k] */
  wk: Matrix;
  /** [d_model, d_v] */
  wv: Matrix;
  /** [d_k] */
  bq?: Vector;
  /** [d_k] */
  bk?: Vector;
  /** [d_v] */
  bv?: Vector;
}

export interface QueryKeyValue {
  /** Q = X·Wq (+ bq), [n, d_k] */
  query: number[][];
  /** K = X·Wk (+ bk), [n, d_k] */
  key: number[][];
  /** V = X·Wv (+ bv), [n, d_v] */
  value: number[][];
}

export interface AttentionOptions {
  /** An explicit mask, [n_queries, n_keys]; true = may attend. */
  mask?: AttentionMask;
  /** Block every key after the query's own position (j > i). Needs as many queries as keys. */
  causal?: boolean;
  /** Block padding keys, [n_keys]; true = real token. */
  keyPadding?: KeyPaddingMask;
  /**
   * The multiplier applied to every raw score: scaled = (Q·Kᵀ) × scale. It is a multiplier, not a
   * divisor. Default 1/√d_k; `scale: 1` gives unscaled dot-product attention. Must be finite and > 0.
   */
  scale?: number;
}

// #endregion

// #region attention-result
export interface AttentionResult {
  /** S = Q·Kᵀ, [n_queries, n_keys]. Always finite. */
  scores: number[][];
  /** S × scale. Always finite. */
  scaledScores: number[][];
  /** The combined mask that was applied; all true when no mask was given. */
  allowed: boolean[][];
  /** M: 0 where allowed, −Infinity where blocked. */
  bias: number[][];
  /** S × scale + M: −Infinity exactly in the blocked cells. */
  maskedScores: number[][];
  /** A: softmax of each row of maskedScores over the keys. Each row sums to 1, or is all 0 when fully masked. */
  weights: number[][];
  /** O = A·V, [n_queries, d_v]. A fully masked row's output is all 0. */
  output: number[][];
  /** fullyMaskedRows[i] is true when query i may attend to no key at all. */
  fullyMaskedRows: boolean[];
  /** The multiplier that was applied to the raw scores. */
  scale: number;
  shape: { nQueries: number; nKeys: number; dK: number; dV: number };
}

export interface SelfAttentionResult extends AttentionResult, QueryKeyValue {
  /** X: the rows Q, K and V were projected from. */
  input: number[][];
}
// #endregion

/**
 * How position information enters self-attention. Exactly one method, so position can never be
 * applied twice: learned and sinusoidal vectors are added to X before the projections; RoPE
 * rotates Q and K after them.
 */
export type PositionOption =
  | { method: "none" }
  | { method: "sinusoidal"; base?: number }
  | { method: "learned"; table: Matrix }
  | { method: "rope"; base?: number; pairing?: RopePairing };

export interface PositionedSelfAttentionResult extends SelfAttentionResult {
  method: PositionOption["method"];
  /** The token embeddings before any position was added. */
  embeddings: number[][];
  /** The position vectors added to the embeddings (learned, sinusoidal), or null. */
  positions: number[][] | null;
  /** For RoPE: Q and K after rotation (the vectors actually scored). Otherwise null. */
  rotatedQuery: number[][] | null;
  rotatedKey: number[][] | null;
}
