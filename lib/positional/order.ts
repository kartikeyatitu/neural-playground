/**
 * A deliberately minimal self-attention step, used only to show what attention does with
 * token order when no position information is present:
 *
 *   output = softmax(X·Xᵀ / √d) · X
 *
 * Real attention first projects X into queries, keys and values with learned matrices
 * (Module 04). Those projections act on each row independently, so they do not change the
 * conclusion shown here: permuting the input rows permutes the output rows the same way
 * (permutation equivariance), and a token's output does not depend on where it sits.
 */
import { dot, softmax, type Matrix } from "../embeddings/vector-math";
import { PositionalError } from "./errors";
import { assertFiniteVector } from "./validate";

export interface AttentionResult {
  /** weights[i][j]: how much position i attends to position j; each row sums to 1. */
  weights: number[][];
  /** outputs[i] = Σⱼ weights[i][j] · X[j]. */
  outputs: number[][];
}

export function simpleSelfAttention(x: Matrix): AttentionResult {
  if (x.length === 0) throw new PositionalError("empty-vector", "Attention needs at least one token.");
  const d = x[0]?.length ?? 0;
  for (const row of x) {
    assertFiniteVector(row, "Each input row");
    if (row.length !== d) throw new PositionalError("length-mismatch", "Every input row must have the same dimension.");
  }
  const weights = x.map((xi) => softmax(x.map((xj) => dot(xi, xj) / Math.sqrt(d))));
  const outputs = weights.map((w) => Array.from({ length: d }, (_, k) => w.reduce((sum, wij, j) => sum + wij * (x[j]?.[k] ?? 0), 0)));
  return { weights, outputs };
}

/** The rows of `x` in the order given by `order` (order[i] = which original row goes to position i). */
export function permuteRows<T>(x: readonly T[], order: readonly number[]): T[] {
  const sorted = [...order].sort((a, b) => a - b);
  if (order.length !== x.length || sorted.some((value, i) => value !== i)) {
    throw new PositionalError("invalid-position", "The order must list every position exactly once.");
  }
  return order.map((i) => x[i] as T);
}

export interface OrderRow {
  /** Index of this token in sequence A, and where the same token sits in the reordered sequence B. */
  positionA: number;
  positionB: number;
  /** Attention outputs for this token without position information, in A and in B. */
  plainA: number[];
  plainB: number[];
  /** The same after adding the position vector of the token's position in each sequence. */
  positionedA: number[];
  positionedB: number[];
  /** Largest coordinate difference between this token's outputs in A and B. */
  plainDifference: number;
  positionedDifference: number;
}

export interface OrderComparison {
  rows: OrderRow[];
  /** Largest difference between any token's output in A and in B. */
  plainDifference: number;
  positionedDifference: number;
}

const maxDifference = (a: readonly number[], b: readonly number[]) => Math.max(0, ...a.map((value, i) => Math.abs(value - (b[i] ?? 0))));

/**
 * Runs simpleSelfAttention on a sequence A and on B = A reordered by `order` (B[k] = A[order[k]]),
 * without and with position vectors, and lines each token's outputs up side by side.
 */
export function compareOrders(x: Matrix, order: readonly number[], positions: Matrix): OrderComparison {
  if (positions.length < x.length) {
    throw new PositionalError("too-long", `The sequence has ${x.length} tokens but there are only ${positions.length} position vectors.`);
  }
  const b = permuteRows(x, order);
  const withPositions = (rows: Matrix) =>
    rows.map((row, i) => {
      const p = positions[i] ?? [];
      if (p.length !== row.length) throw new PositionalError("length-mismatch", "Token and position vectors must have the same dimension.");
      return row.map((value, k) => value + (p[k] ?? 0));
    });
  const plainA = simpleSelfAttention(x).outputs;
  const plainB = simpleSelfAttention(b).outputs;
  const positionedA = simpleSelfAttention(withPositions(x)).outputs;
  const positionedB = simpleSelfAttention(withPositions(b)).outputs;
  const rows = x.map((_, i): OrderRow => {
    const j = order.indexOf(i);
    const row = {
      positionA: i,
      positionB: j,
      plainA: plainA[i] ?? [],
      plainB: plainB[j] ?? [],
      positionedA: positionedA[i] ?? [],
      positionedB: positionedB[j] ?? [],
    };
    return { ...row, plainDifference: maxDifference(row.plainA, row.plainB), positionedDifference: maxDifference(row.positionedA, row.positionedB) };
  });
  return {
    rows,
    plainDifference: Math.max(0, ...rows.map((r) => r.plainDifference)),
    positionedDifference: Math.max(0, ...rows.map((r) => r.positionedDifference)),
  };
}
