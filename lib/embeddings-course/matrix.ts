/**
 * Embeddings Implement, lesson 2: the embedding matrix. Values and sizes reuse
 * lib/embeddings/table.ts; this module adds the explicit, validated contract.
 * `// #region` blocks are shown on the Implement page.
 */
import { BYTES_PER_VALUE, memoryBytes, parameterCount, seededTable } from "../embeddings/table";
import type { Vector } from "../embeddings/vector-math";
import { EmbeddingError } from "./errors";

/** Largest table the course will create in memory; bigger sizes are only calculated. */
export const MAX_CREATED_VALUES = 100_000;

// #region embedding-matrix
/** A V × d table: row t is the embedding of vocabulary[t]. */
export interface EmbeddingMatrix {
  readonly vocabulary: readonly string[];
  readonly values: readonly Vector[];
}

/** One row per token, d columns, filled with small repeatable random values as at initialisation. */
export function createEmbeddingMatrix(vocabulary: readonly string[], dimension: number, seed = 1): EmbeddingMatrix {
  if (vocabulary.length === 0) throw new EmbeddingError("empty-vocabulary", "The vocabulary needs at least one token.");
  const duplicate = vocabulary.find((token, i) => vocabulary.indexOf(token) !== i);
  if (duplicate !== undefined) throw new EmbeddingError("duplicate-token", `“${duplicate}” appears twice; every token needs its own row.`);
  if (!Number.isInteger(dimension) || dimension < 1) throw new EmbeddingError("invalid-dimension", "The dimension must be a positive whole number.");
  if (vocabulary.length * dimension > MAX_CREATED_VALUES) {
    throw new EmbeddingError("invalid-dimension", `This lab creates tables of at most ${MAX_CREATED_VALUES.toLocaleString("en-US")} values.`);
  }
  return { vocabulary: [...vocabulary], values: seededTable(vocabulary.length, dimension, seed) };
}
// #endregion

// #region matrix-shape
export interface MatrixShape {
  rows: number; // V: one per token
  columns: number; // d: the embedding dimension
  parameters: number; // V × d learned numbers
  bytesFp32: number; // 4 bytes each
  bytesFp16: number; // 2 bytes each
}

/** Size and memory of a V × d table, without creating it. */
export function matrixShape(v: number, d: number): MatrixShape {
  return {
    rows: v,
    columns: d,
    parameters: parameterCount(v, d),
    bytesFp32: memoryBytes(v, d, BYTES_PER_VALUE.fp32),
    bytesFp16: memoryBytes(v, d, BYTES_PER_VALUE.fp16),
  };
}
// #endregion

// #region get-row
/** Row `id` of the table. IDs are whole numbers from 0 to V − 1. */
export function getRow(matrix: EmbeddingMatrix, id: number): Vector {
  if (!Number.isInteger(id) || id < 0 || id >= matrix.values.length) {
    throw new EmbeddingError("id-out-of-range", `Token ID ${id} is not between 0 and ${matrix.values.length - 1}.`);
  }
  return matrix.values[id] as Vector;
}
// #endregion
