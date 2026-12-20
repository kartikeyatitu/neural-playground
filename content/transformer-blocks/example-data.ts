/**
 * The Transformer Blocks worked example: two tokens, d_model = 4, two heads of width 2, FFN width
 * d_ff = 8 (= 4 · d_model). Only INPUTS are stored here; every intermediate value shown in the
 * lesson, lab and course is computed by lib/transformer. The weights are hand-made 0/±1 (and ½)
 * matrices chosen so each step can be checked on paper. They are not trained parameters.
 */
import type { MultiHeadWeights } from "../../lib/attention/multi-head";
import type { FeedForwardWeights, SwiGluWeights } from "../../lib/transformer/layers";

export const BLOCK_TOKENS = ["t₀", "t₁"] as const;

/** X [2, 4]: the residual stream entering the block. */
export const BLOCK_X = [
  [1, 2, 3, 4],
  [2, 0, -2, 0],
] as const;

export const BLOCK_D_MODEL = 4;
export const BLOCK_D_FF = 8;
export const BLOCK_CONFIG = { dModel: 4, heads: 2 } as const;

const I4 = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
] as const;

/** Attention: queries and keys are the inputs themselves, values too; W_O halves the result. */
export const BLOCK_ATTENTION: MultiHeadWeights = {
  wq: I4,
  wk: I4,
  wv: I4,
  wo: [
    [0.5, 0, 0, 0],
    [0, 0.5, 0, 0],
    [0, 0, 0.5, 0],
    [0, 0, 0, 0.5],
  ],
};

/**
 * Standard FFN W₁ [4, 8]: hidden units 0–3 copy +x, units 4–7 copy −x, so ReLU keeps the positive
 * and the negative parts separately. W₂ [8, 4] adds them back with weights ½ and −½: with ReLU the
 * FFN returns ½·x exactly (ReLU(x) − ReLU(−x) = x).
 */
export const BLOCK_FFN: FeedForwardWeights = {
  w1: [
    [1, 0, 0, 0, -1, 0, 0, 0],
    [0, 1, 0, 0, 0, -1, 0, 0],
    [0, 0, 1, 0, 0, 0, -1, 0],
    [0, 0, 0, 1, 0, 0, 0, -1],
  ],
  w2: [
    [0.5, 0, 0, 0],
    [0, 0.5, 0, 0],
    [0, 0, 0.5, 0],
    [0, 0, 0, 0.5],
    [-0.5, 0, 0, 0],
    [0, -0.5, 0, 0],
    [0, 0, -0.5, 0],
    [0, 0, 0, -0.5],
  ],
};

/** SwiGLU with d_ff = 4: gate reads x, up reads a constant-ish copy, down returns to d_model. */
export const BLOCK_SWIGLU: SwiGluWeights = {
  wGate: I4,
  wUp: [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ],
  wDown: [
    [0.5, 0, 0, 0],
    [0, 0.5, 0, 0],
    [0, 0, 0.5, 0],
    [0, 0, 0, 0.5],
  ],
};
