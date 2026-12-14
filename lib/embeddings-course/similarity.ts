/**
 * Embeddings Implement, lesson 4: similarity and nearest neighbours. The arithmetic is the
 * shared code in lib/embeddings (vector-math, similarity, neighbours).
 */
import { nearestNeighbours, type Neighbour } from "../embeddings/neighbours";
import { analyseVectors } from "../embeddings/similarity";
import type { Vector } from "../embeddings/vector-math";
import { EmbeddingError } from "./errors";
import type { EmbeddingMatrix } from "./matrix";

// #region cosine-similarity
/** cos θ = (a · b) / (‖a‖ ‖b‖), between −1 and 1. Undefined, so an error, for a zero vector. */
export function cosineSimilarity(a: Vector, b: Vector): number {
  const result = analyseVectors(a, b);
  if (!result.ok) throw new EmbeddingError("invalid-dimension", `Cannot compare these vectors (${result.reason}).`);
  if (!result.cosine.defined) throw new EmbeddingError("zero-vector", "A zero vector has no direction, so cosine similarity is undefined.");
  return result.cosine.value;
}
// #endregion

// #region most-similar
/** The k tokens whose rows point most nearly the same way as `token`'s row. */
export function mostSimilar(matrix: EmbeddingMatrix, token: string, k: number): Neighbour[] {
  const id = matrix.vocabulary.indexOf(token);
  if (id === -1) throw new EmbeddingError("unknown-token", `“${token}” is not in the vocabulary.`);
  return nearestNeighbours(matrix.vocabulary, matrix.values, id, k);
}
// #endregion
