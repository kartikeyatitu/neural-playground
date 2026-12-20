/**
 * Simplified multiplication counts for one attention head on one sequence.
 *
 * These are NOT runtime FLOPs or memory use. They count only the multiplications of the matrix
 * products, and leave out: the roughly equal number of additions, the biases, the scaling, the n²
 * exponentials and divisions of softmax, memory traffic, and everything a real kernel does
 * differently (fused operations, tiling, reduced precision). They show how cost GROWS: the
 * projections grow linearly with n, the score and aggregation steps quadratically.
 *
 * Multi-head attention multiplies the per-head counts by the number of heads and adds the output
 * projection (multiHeadAttentionCost in multi-head-cost.ts); a batch multiplies everything by the batch size.
 */
import { AttentionError } from "./errors";

export interface AttentionCost {
  /** Q, K and V: n · d_model · (2·d_k + d_v)  — grows like n. */
  projectionMultiplications: number;
  /** S = Q·Kᵀ: n² · d_k  — grows like n². */
  scoreMultiplications: number;
  /** O = A·V: n² · d_v  — grows like n². */
  aggregationMultiplications: number;
  /** Score plus aggregation: n² · (d_k + d_v). */
  attentionMultiplications: number;
  /** Sum of all the counts above. */
  totalMultiplications: number;
  /** The n × n attention matrix, per head and per sequence: n² numbers. */
  attentionMatrixEntries: number;
}

function assertCount(value: number, name: string): void {
  if (!Number.isSafeInteger(value) || value < 1) {
    throw new AttentionError("invalid-dimension", `${name} must be a whole number of at least 1, not ${value}.`);
  }
}

// #region attention-cost
export function attentionCost(sequenceLength: number, dModel: number, dK: number, dV: number): AttentionCost {
  assertCount(sequenceLength, "The sequence length n");
  assertCount(dModel, "d_model");
  assertCount(dK, "d_k");
  assertCount(dV, "d_v");
  const n = sequenceLength;
  const projectionMultiplications = n * dModel * (2 * dK + dV);
  const scoreMultiplications = n * n * dK;
  const aggregationMultiplications = n * n * dV;
  const attentionMultiplications = scoreMultiplications + aggregationMultiplications;
  const totalMultiplications = projectionMultiplications + attentionMultiplications;
  if (!Number.isSafeInteger(totalMultiplications)) {
    throw new AttentionError("too-large", "These sizes give a count too large to represent exactly.");
  }
  return {
    projectionMultiplications,
    scoreMultiplications,
    aggregationMultiplications,
    attentionMultiplications,
    totalMultiplications,
    attentionMatrixEntries: n * n,
  };
}
// #endregion
