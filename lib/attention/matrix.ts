/**
 * Matrix transpose and multiplication, checked. Matrices are arrays of rows: matrix[i][j] is
 * row i, column j, and a matrix with r rows and c columns has shape [r, c].
 */
import { vectorTimesMatrix, type Matrix } from "../embeddings/vector-math";
import { AttentionError } from "./errors";
import { assertEntries, assertMatrix } from "./validate";

// #region transpose-matrix
/** Aᵀ: rows become columns. Shape [r, c] → [c, r], and Aᵀ[j][i] = A[i][j]. */
export function transposeMatrix(matrix: Matrix): number[][] {
  const { rows, columns } = assertMatrix(matrix, "The matrix");
  return Array.from({ length: columns }, (_, j) => Array.from({ length: rows }, (_, i) => matrix[i]?.[j] ?? 0));
}
// #endregion

// #region matrix-multiply
/**
 * A·B: entry [i][j] is the dot product of row i of A with column j of B.
 * [r, m] · [m, c] → [r, c]. The inner sizes (m) must match.
 */
export function matrixMultiply(left: Matrix, right: Matrix): number[][] {
  const a = assertMatrix(left, "The left matrix");
  const b = assertMatrix(right, "The right matrix");
  if (a.columns !== b.rows) {
    throw new AttentionError(
      "shape-mismatch",
      `[${a.rows}, ${a.columns}] · [${b.rows}, ${b.columns}]: the inner sizes ${a.columns} and ${b.rows} must be equal.`,
    );
  }
  assertEntries(a.rows, b.columns, "The product");
  // Each result row is one row of A times the whole of B.
  const product = left.map((row) => vectorTimesMatrix(row, right));
  if (!product.every((row) => row.every(Number.isFinite))) {
    throw new AttentionError("non-finite", "The product overflowed: a result is too large to represent as a finite number.");
  }
  return product;
}
// #endregion
