/**
 * Embeddings Implement, lesson 3: from text to rows. Tokenising reuses the Experiment's toy
 * tokenizer (lowercase, split on spaces and punctuation); one-hot maths reuses vector-math.
 */
import { tokenizeToy } from "../embeddings/lookup";
import { oneHot, vectorTimesMatrix, type Vector } from "../embeddings/vector-math";
import { EmbeddingError } from "./errors";
import { getRow, type EmbeddingMatrix } from "./matrix";

// #region token-ids
/** The token ID for every token in `text`, using the matrix's vocabulary. Unknown tokens are an error. */
export function tokenIds(matrix: EmbeddingMatrix, text: string): number[] {
  return tokenizeToy(text, matrix.vocabulary).tokens.map((token) => {
    if (token.id === null) throw new EmbeddingError("unknown-token", `“${token.text}” is not in the vocabulary.`);
    return token.id;
  });
}
// #endregion

// #region lookup-sequence
/** One row per ID, in order. Repeated IDs give repeated (identical) rows. */
export function lookupSequence(matrix: EmbeddingMatrix, ids: readonly number[]): Vector[] {
  return ids.map((id) => getRow(matrix, id));
}
// #endregion

// #region one-hot-lookup
/** The same lookup as a matrix product: onehot(id) · E keeps only row `id`. */
export function oneHotLookup(matrix: EmbeddingMatrix, id: number): number[] {
  getRow(matrix, id); // same validation as a direct lookup
  return vectorTimesMatrix(oneHot(id, matrix.values.length), matrix.values);
}
// #endregion
