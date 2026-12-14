/**
 * Embeddings Implement, lesson 7: the whole input pipeline, every stage kept for display.
 * Text → tokens → IDs → rows of E → X = E + P → similarities between positions.
 */
import { tokenizeToy } from "../embeddings/lookup";
import { addPositions } from "../embeddings/positional";
import type { Matrix, Vector } from "../embeddings/vector-math";
import { EmbeddingError } from "./errors";
import { lookupSequence, tokenIds } from "./lookup";
import type { EmbeddingMatrix } from "./matrix";
import { cosineSimilarity } from "./similarity";

export interface PipelineResult {
  tokens: string[];
  ids: number[];
  embeddings: Vector[];
  positions: Vector[];
  inputs: number[][];
}

// #region embed-text
/** Every stage from text to the vectors the first Transformer block receives. */
export function embedText(matrix: EmbeddingMatrix, positionTable: Matrix, text: string): PipelineResult {
  const tokens = tokenizeToy(text, matrix.vocabulary).tokens.map((t) => t.text);
  const ids = tokenIds(matrix, text); // 1. text → IDs (unknown tokens are an error)
  if (ids.length > positionTable.length) {
    throw new EmbeddingError("too-long", `This position table covers ${positionTable.length} positions; the text has ${ids.length} tokens.`);
  }
  const embeddings = lookupSequence(matrix, ids); // 2. IDs → rows of E
  const positions = positionTable.slice(0, ids.length); // 3. one position vector per position
  const inputs = addPositions(embeddings, positions); // 4. X = E + P
  return { tokens, ids, embeddings, positions, inputs };
}
// #endregion

// #region compare-positions
/** Cosine similarity between two positions, before and after adding position vectors. */
export function comparePositions(result: PipelineResult, i: number, j: number): { embeddings: number; inputs: number } {
  const [ei, ej, xi, xj] = [result.embeddings[i], result.embeddings[j], result.inputs[i], result.inputs[j]];
  if (!ei || !ej || !xi || !xj) throw new EmbeddingError("id-out-of-range", "Both positions must be in the sequence.");
  return { embeddings: cosineSimilarity(ei, ej), inputs: cosineSimilarity(xi, xj) };
}
// #endregion
