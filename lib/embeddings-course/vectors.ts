/**
 * Embeddings Implement, lesson 1: vectors, dimensions, dot product and magnitude.
 *
 * The arithmetic is not reimplemented here: dot products and lengths come from
 * lib/embeddings/vector-math.ts, the same code the Learn lesson and the Experiment use, and
 * input checks reuse validatePair from lib/embeddings/similarity.ts. This module adds the
 * explicit contract a learner writes against: what counts as a valid vector, and the error
 * thrown when it is not.
 *
 * `// #region` blocks are shown on the Implement page (`npm run snippets`).
 */
import { validatePair, type VectorProblem } from "../embeddings/similarity";
import { dot, norm, type Vector } from "../embeddings/vector-math";

export type { Vector, VectorProblem };

// #region vector-error
/** Thrown for vectors the operations cannot accept, with the reason as `problem`. */
export class VectorError extends RangeError {
  readonly problem: VectorProblem;

  constructor(problem: VectorProblem) {
    super(VECTOR_ERROR_MESSAGES[problem]);
    this.name = "VectorError";
    this.problem = problem;
  }
}

export const VECTOR_ERROR_MESSAGES: Record<VectorProblem, string> = {
  empty: "A vector needs at least one component.",
  "dimension-mismatch": "Both vectors must have the same number of components.",
  "non-finite": "Every component must be a finite number.",
};
// #endregion

// #region create-vector
/** A vector is an ordered list of numbers. Rejects empty lists and NaN or ±Infinity. */
export function createVector(components: readonly number[]): Vector {
  const problem = validatePair(components, components);
  if (problem) throw new VectorError(problem);
  return Object.freeze([...components]);
}

/** The dimension of a vector is its number of components. */
export function dimension(v: Vector): number {
  return v.length;
}
// #endregion

// #region dot-product
/**
 * a · b = a₁b₁ + a₂b₂ + … + aₙbₙ: multiply matching components, then add.
 * Both vectors must be valid and have the same dimension.
 */
export function dotProduct(a: Vector, b: Vector): number {
  const problem = validatePair(a, b);
  if (problem) throw new VectorError(problem);
  return dot(a, b); // from lib/embeddings/vector-math.ts
}
// #endregion

// #region magnitude
/** ‖v‖ = √(v₁² + v₂² + … + vₙ²), which is the same as √(v · v). */
export function magnitude(v: Vector): number {
  const problem = validatePair(v, v);
  if (problem) throw new VectorError(problem);
  return norm(v); // from lib/embeddings/vector-math.ts
}
// #endregion
