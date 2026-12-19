/** Weighted aggregation of values: how attention weights turn into output vectors (O = A·V). */
import type { Matrix, Vector } from "../embeddings/vector-math";
import { AttentionError } from "./errors";
import { assertEntries, assertMatrix, assertVector } from "./validate";

function assertWeightsMatchValues(weights: Vector, values: Matrix): void {
  assertVector(weights, "The weights");
  assertMatrix(values, "The values V");
  if (weights.length !== values.length) {
    throw new AttentionError("shape-mismatch", `There are ${weights.length} weights but ${values.length} value rows; there must be one weight per value.`);
  }
}

// #region value-contributions
/** Each value row times its weight: contribution j = wⱼ · vⱼ. Summing them gives the output. */
export function valueContributions(weights: Vector, values: Matrix): number[][] {
  assertWeightsMatchValues(weights, values);
  return values.map((row, j) => row.map((value) => (weights[j] ?? 0) * value));
}
// #endregion

// #region weighted-sum
/** o = Σⱼ wⱼ · vⱼ: one query's output, a mix of the value rows. [n_k] and [n_k, d_v] → [d_v]. */
export function weightedSum(weights: Vector, values: Matrix): number[] {
  assertWeightsMatchValues(weights, values);
  const width = values[0]?.length ?? 0;
  return Array.from({ length: width }, (_, c) => values.reduce((sum, row, j) => sum + (weights[j] ?? 0) * (row[c] ?? 0), 0));
}
// #endregion

// #region aggregate-values
/** O = A·V: every query's weighted sum. [n_q, n_k] · [n_k, d_v] → [n_q, d_v]. */
export function aggregateValues(weights: Matrix, values: Matrix): number[][] {
  const a = assertMatrix(weights, "The attention weights");
  const v = assertMatrix(values, "The values V");
  assertEntries(a.rows, v.columns, "The output");
  return weights.map((row) => weightedSum(row, values));
}
// #endregion
