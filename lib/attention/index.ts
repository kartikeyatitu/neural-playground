/**
 * Single-head attention mathematics: the source of truth for the Self-Attention lesson, lab and
 * course. Pure TypeScript, no React. Conventions:
 *
 * - Shapes: X [n, d_model], Wq/Wk [d_model, d_k], Wv [d_model, d_v], Q/K [n, d_k], V [n, d_v],
 *   S and A [n_q, n_k], O [n_q, d_v]. d_k and d_v are independent.
 * - Masks: true = may attend, false = blocked (as PyTorch SDPA; the opposite of nn.MultiheadAttention).
 * - scale: a multiplier on Q·Kᵀ, default 1/√d_k.
 * - Fully masked rows: zero weights, zero output, flagged in fullyMaskedRows.
 * - Limits (this library, not Transformers): see limits.ts.
 */
export * from "./aggregation";
export * from "./complexity";
export * from "./errors";
export * from "./limits";
export * from "./masks";
export * from "./matrix";
export * from "./projection";
export * from "./scaled-dot-product";
export * from "./scores";
export * from "./self-attention";
export * from "./softmax";
export type * from "./types";
export * from "./validate";
