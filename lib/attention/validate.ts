/**
 * Input checks for the attention functions. Shapes and sizes are checked before values, and both
 * before any result is allocated. Each check throws an AttentionError naming the problem.
 */
import type { Matrix, Vector } from "../embeddings/vector-math";
import { AttentionError } from "./errors";
import { MAX_ATTENTION_DIMENSION, MAX_ATTENTION_ENTRIES, MAX_ATTENTION_SEQUENCE_LENGTH } from "./limits";

export interface MatrixShape {
  rows: number;
  columns: number;
}

/** A non-empty rectangular matrix within the size limits. Values are not checked. */
export function assertMatrixShape(matrix: Matrix, name: string): MatrixShape {
  const rows = matrix.length;
  if (rows === 0) throw new AttentionError("empty-matrix", `${name} has no rows.`);
  const columns = matrix[0]?.length ?? 0;
  if (columns === 0) throw new AttentionError("empty-matrix", `${name} has rows with no values.`);
  if (rows > MAX_ATTENTION_DIMENSION || columns > MAX_ATTENTION_DIMENSION) {
    throw new AttentionError(
      "invalid-dimension",
      `${name} is ${rows} × ${columns}; this library accepts at most ${MAX_ATTENTION_DIMENSION} rows and ${MAX_ATTENTION_DIMENSION} columns.`,
    );
  }
  for (const row of matrix) {
    if (row.length !== columns) {
      throw new AttentionError("ragged-matrix", `Every row of ${name} must have ${columns} values; one has ${row.length}.`);
    }
  }
  return { rows, columns };
}

/** A matrix of finite numbers: assertMatrixShape plus no NaN, +∞ or −∞. */
export function assertMatrix(matrix: Matrix, name: string): MatrixShape {
  const shape = assertMatrixShape(matrix, name);
  for (const row of matrix) {
    if (!row.every(Number.isFinite)) {
      throw new AttentionError("non-finite", `${name} contains a value that is not a finite number.`);
    }
  }
  return shape;
}

/** A non-empty vector of finite numbers. */
export function assertVector(vector: Vector, name: string): void {
  if (vector.length === 0) throw new AttentionError("empty-vector", `${name} has no values.`);
  if (vector.length > MAX_ATTENTION_DIMENSION) {
    throw new AttentionError("invalid-dimension", `${name} has ${vector.length} values; this library accepts at most ${MAX_ATTENTION_DIMENSION}.`);
  }
  if (!vector.every(Number.isFinite)) throw new AttentionError("non-finite", `${name} contains a value that is not a finite number.`);
}

/** A number of queries or keys: a whole number from 1 to MAX_ATTENTION_SEQUENCE_LENGTH. */
export function assertSequenceLength(length: number, name = "The sequence"): void {
  if (!Number.isInteger(length) || length < 1) {
    throw new AttentionError("too-long", `${name} must have a whole number of positions, at least 1, not ${length}.`);
  }
  if (length > MAX_ATTENTION_SEQUENCE_LENGTH) {
    throw new AttentionError(
      "too-long",
      `${name} has ${length} positions; this educational library accepts at most ${MAX_ATTENTION_SEQUENCE_LENGTH}.`,
    );
  }
}

/** A dimension such as d_k: a whole number from 1 to MAX_ATTENTION_DIMENSION. */
export function assertDimension(d: number, name = "The dimension"): void {
  if (!Number.isInteger(d) || d < 1 || d > MAX_ATTENTION_DIMENSION) {
    throw new AttentionError("invalid-dimension", `${name} must be a whole number from 1 to ${MAX_ATTENTION_DIMENSION}, not ${d}.`);
  }
}

/** A result of rows × columns numbers must fit in MAX_ATTENTION_ENTRIES. */
export function assertEntries(rows: number, columns: number, name = "The result"): void {
  if (rows * columns > MAX_ATTENTION_ENTRIES) {
    throw new AttentionError("too-large", `${name} would hold ${rows * columns} numbers; this library allows at most ${MAX_ATTENTION_ENTRIES}.`);
  }
}

/** The score multiplier: finite and above 0. */
export function assertScale(scale: number): void {
  if (!Number.isFinite(scale) || scale <= 0) {
    throw new AttentionError("invalid-scale", `The scale multiplies every score and must be a finite number above 0, not ${scale}.`);
  }
}
