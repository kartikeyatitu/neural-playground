/** Learned linear projections: how one input matrix X becomes queries, keys and values. */
import type { Matrix, Vector } from "../embeddings/vector-math";
import { AttentionError } from "./errors";
import { matrixMultiply } from "./matrix";
import type { ProjectionWeights, QueryKeyValue } from "./types";
import { assertMatrix, assertSequenceLength, assertVector } from "./validate";

// #region linear-projection
/**
 * X·W (+ b): every input row x (d_in numbers) becomes x·W (d_out numbers).
 * [n, d_in] · [d_in, d_out] → [n, d_out]. The optional bias [d_out] is added to every row.
 */
export function linearProjection(input: Matrix, weights: Matrix, bias?: Vector): number[][] {
  const projected = matrixMultiply(input, weights);
  if (bias === undefined) return projected;
  assertVector(bias, "The bias");
  const width = weights[0]?.length ?? 0;
  if (bias.length !== width) {
    throw new AttentionError("shape-mismatch", `The bias needs one value per output column (${width}), not ${bias.length}.`);
  }
  return projected.map((row) => row.map((value, j) => value + (bias[j] ?? 0)));
}
// #endregion

// #region create-query-key-value
/**
 * Q = X·Wq, K = X·Wk, V = X·Wv: three learned views of the same input rows.
 * Wq and Wk must produce the same width d_k, because every query is compared with every key;
 * Wv may produce any width d_v.
 */
export function createQueryKeyValue(input: Matrix, weights: ProjectionWeights): QueryKeyValue {
  const x = assertMatrix(input, "The input X");
  assertSequenceLength(x.rows, "The input X");
  const wq = assertMatrix(weights.wq, "Wq");
  const wk = assertMatrix(weights.wk, "Wk");
  assertMatrix(weights.wv, "Wv");
  if (wq.columns !== wk.columns) {
    throw new AttentionError("shape-mismatch", `Wq and Wk must give queries and keys the same width d_k (${wq.columns} and ${wk.columns}).`);
  }
  return {
    query: linearProjection(input, weights.wq, weights.bq),
    key: linearProjection(input, weights.wk, weights.bk),
    value: linearProjection(input, weights.wv, weights.bv),
  };
}
// #endregion
