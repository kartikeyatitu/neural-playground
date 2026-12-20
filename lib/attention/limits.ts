/**
 * Size limits of this educational library. They keep every matrix small enough to build in a
 * browser tab, and they are checked before anything large is allocated. They are limits of this
 * implementation, not of Transformers: production models attend over far longer sequences, using
 * optimised kernels that never build the full matrices shown here.
 */

/** Longest sequence (number of queries or keys) the attention functions accept. */
export const MAX_ATTENTION_SEQUENCE_LENGTH = 512;

/** Widest dimension (d_model, d_k, d_v) and tallest matrix the matrix functions accept. */
export const MAX_ATTENTION_DIMENSION = 1024;

/** Most entries a single result matrix may hold (2²¹ ≈ 2.1 million numbers). */
export const MAX_ATTENTION_ENTRIES = 2 ** 21;

/** Most attention heads multiHeadAttention accepts. */
export const MAX_ATTENTION_HEADS = 64;
