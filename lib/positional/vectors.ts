/**
 * Positions as numbers and as vectors (Implement lessons 1 and 4).
 *
 * A position is a whole-number index into the sequence, counted from 0. A position vector is
 * a list of exactly d_model numbers, so that it can be added, component by component, to a
 * token embedding of the same width. X = E + PE applies that addition to every token at once.
 */
import type { Matrix, Vector } from "../embeddings/vector-math";
import { PositionalError } from "./errors";
import { addPositionToEmbedding } from "./learned";
import { assertDimension, assertFiniteVector, assertSequenceLength } from "./validate";

// #region position-indices
/** The positions of a sequence of `length` tokens: 0, 1, …, length − 1. Counting starts at 0. */
export function positionIndices(length: number): number[] {
  assertSequenceLength(length);
  return Array.from({ length }, (_, position) => position);
}
// #endregion

// #region create-position-vector
/**
 * A position vector for a model of width dModel: exactly dModel finite numbers, so that it can
 * be added to a token embedding of the same width. Returns a copy; the input is not changed.
 */
export function createPositionVector(components: Vector, dModel: number): number[] {
  assertDimension(dModel);
  assertFiniteVector(components, "The position vector");
  if (components.length !== dModel) {
    throw new PositionalError(
      "length-mismatch",
      `A position vector for d_model = ${dModel} needs ${dModel} components, not ${components.length}.`,
    );
  }
  return [...components];
}
// #endregion

// #region add-positional-encodings
/**
 * X = E + PE for a whole sequence: token i receives row i of the positional matrix. The matrix
 * may have more rows than there are tokens (the extra rows are unused), but never fewer.
 */
export function addPositionalEncodings(embeddings: Matrix, positionalMatrix: Matrix): number[][] {
  if (embeddings.length === 0) {
    throw new PositionalError("empty-sequence", "There are no token embeddings to add positions to.");
  }
  if (positionalMatrix.length < embeddings.length) {
    throw new PositionalError(
      "too-long",
      `The sequence has ${embeddings.length} tokens but the positional matrix covers only ${positionalMatrix.length} positions.`,
    );
  }
  return embeddings.map((embedding, position) => addPositionToEmbedding(embedding, positionalMatrix[position] ?? []));
}
// #endregion
