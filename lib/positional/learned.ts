/**
 * Learned absolute position embeddings: a table P with one row per supported position, looked up
 * by position index and added to the token embedding (xᵢ = E[tᵢ] + P[i]). In a real model every
 * value of P is a trained parameter; here a table is either hand-made example data or a seeded
 * random initialisation, the state before any training.
 */
import { seededTable } from "../embeddings/table";
import type { Matrix, Vector } from "../embeddings/vector-math";
import { PositionalError } from "./errors";
import { assertDimension, assertFiniteVector, assertPosition, assertSameLength, assertSequenceLength } from "./validate";

/** Spread of the random initial values, like the small values frameworks start from. */
export const INITIAL_SCALE = 0.1;

// #region learned-table
/**
 * A maxLength × d table of small repeatable random values: what a learned table looks like
 * before training. Values lie in [−INITIAL_SCALE, INITIAL_SCALE].
 */
export function createLearnedPositionTable(maxLength: number, d: number, seed = 1): number[][] {
  assertSequenceLength(maxLength);
  assertDimension(d);
  // seededTable gives values in [−0.5, 0.5] rounded to 2 decimals; scale them to ±INITIAL_SCALE.
  return seededTable(maxLength, d, seed).map((row) => row.map((value) => Math.round(value * 2 * INITIAL_SCALE * 1000) / 1000 || 0));
}
// #endregion

// #region lookup-position
/** Row `position` of a learned table. Positions past the last row have no vector at all. */
export function lookupPosition(table: Matrix, position: number): Vector {
  assertPosition(position);
  const row = table[position];
  if (!row) {
    throw new PositionalError(
      "too-long",
      `This table has rows for positions 0 to ${table.length - 1}. Position ${position} has no learned vector.`,
    );
  }
  return row;
}
// #endregion

// #region add-position-to-embedding
/** x = e + p: the input vector for a token embedding e at a position with vector p. */
export function addPositionToEmbedding(embedding: Vector, position: Vector): number[] {
  assertFiniteVector(embedding, "The token embedding");
  assertFiniteVector(position, "The position vector");
  assertSameLength(embedding, position);
  return embedding.map((value, i) => value + (position[i] ?? 0));
}
// #endregion

// #region update-position-row
/**
 * One illustrative gradient-descent step on a learned table: P[p] ← P[p] − η · g. Returns a new
 * table in which only row `position` has changed, because only that position was used. The
 * gradient g is supplied by the caller; in a real model it comes from back-propagating the loss.
 */
export function updatePositionRow(table: Matrix, position: number, gradient: Vector, learningRate: number): number[][] {
  const row = lookupPosition(table, position);
  assertFiniteVector(gradient, "The gradient");
  assertSameLength(row, gradient);
  if (!Number.isFinite(learningRate) || learningRate <= 0) {
    throw new PositionalError("invalid-learning-rate", `The learning rate must be a finite number above 0, not ${learningRate}.`);
  }
  return table.map((values, p) => (p === position ? values.map((value, i) => value - learningRate * (gradient[i] ?? 0)) : [...values]));
}
// #endregion
