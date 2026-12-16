/**
 * The three methods applied to the same two tokens, so their behaviour can be compared:
 *
 * - learned:    score = (a + P[i]) · (b + P[j])          P = a learned position table
 * - sinusoidal: score = (a + PE(i)) · (b + PE(j))        PE = the fixed sinusoidal encoding
 * - rope:       score = R(i)a · R(j)b                     rotations of the vectors themselves
 *
 * a and b stand in for a query and a key. Real attention first projects the inputs with learned
 * matrices (Module 04); leaving that out keeps the comparison about position alone.
 * Each score is also computed with both positions moved by the same `shift`, which tests
 * whether a method depends only on the offset j − i.
 */
import { dot, type Matrix, type Vector } from "../embeddings/vector-math";
import { PositionalError } from "./errors";
import { addPositionToEmbedding, lookupPosition } from "./learned";
import { applyRoPE } from "./rope";
import { createSinusoidalEncoding } from "./sinusoidal";
import { assertFiniteVector, assertPosition, assertSameLength } from "./validate";

export type MethodId = "learned" | "sinusoidal" | "rope";

export interface MethodResult {
  method: MethodId;
  /** The two vectors that are compared: inputs with positions added, or rotated vectors for RoPE. */
  first: number[] | null;
  second: number[] | null;
  score: number | null;
  /** The score with both positions moved by `shift`. */
  shiftedScore: number | null;
  /** Why a score could not be computed (e.g. a position beyond the learned table). */
  problem: string | null;
}

export interface MethodComparison {
  offset: number;
  results: MethodResult[];
}

/** Whether a method's score stayed the same under the common shift (null if it could not be computed). */
export function isShiftInvariant(result: MethodResult, tolerance = 1e-9): boolean | null {
  if (result.score === null || result.shiftedScore === null) return null;
  return Math.abs(result.score - result.shiftedScore) <= tolerance;
}

function attempt(method: MethodId, run: (i: number, j: number) => { first: number[]; second: number[] }, i: number, j: number, shift: number): MethodResult {
  try {
    const { first, second } = run(i, j);
    let shiftedScore: number | null = null;
    let problem: string | null = null;
    try {
      const shifted = run(i + shift, j + shift);
      shiftedScore = dot(shifted.first, shifted.second);
    } catch (error) {
      if (!(error instanceof PositionalError)) throw error;
      problem = `Shifted: ${error.message}`;
    }
    return { method, first, second, score: dot(first, second), shiftedScore, problem };
  } catch (error) {
    if (!(error instanceof PositionalError)) throw error;
    return { method, first: null, second: null, score: null, shiftedScore: null, problem: error.message };
  }
}

export function compareMethods(a: Vector, b: Vector, i: number, j: number, shift: number, learnedTable: Matrix): MethodComparison {
  assertFiniteVector(a, "The first vector");
  assertFiniteVector(b, "The second vector");
  assertSameLength(a, b);
  assertPosition(i);
  assertPosition(j);
  assertPosition(shift);
  const d = a.length;
  return {
    offset: j - i,
    results: [
      attempt("learned", (p, q) => ({ first: addPositionToEmbedding(a, lookupPosition(learnedTable, p)), second: addPositionToEmbedding(b, lookupPosition(learnedTable, q)) }), i, j, shift),
      attempt("sinusoidal", (p, q) => ({ first: addPositionToEmbedding(a, createSinusoidalEncoding(p, d)), second: addPositionToEmbedding(b, createSinusoidalEncoding(q, d)) }), i, j, shift),
      attempt("rope", (p, q) => ({ first: applyRoPE(a, p), second: applyRoPE(b, q) }), i, j, shift),
    ],
  };
}
