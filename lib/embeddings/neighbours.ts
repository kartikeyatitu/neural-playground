/**
 * Nearest neighbours by cosine similarity. Measures how alike two vectors' directions are,
 * which is evidence of similar usage in training, never proof of equal meaning.
 */
import { analyseVectors } from "./similarity";
import type { Matrix } from "./vector-math";

export interface Neighbour {
  id: number;
  token: string;
  cosine: number;
  degrees: number;
}

/**
 * The k rows most similar to row `queryId`, most similar first. The query itself and rows whose
 * cosine is undefined (zero vectors, such as a padding row) are skipped. Ties go to the lower ID.
 */
export function nearestNeighbours(vocabulary: readonly string[], values: Matrix, queryId: number, k: number): Neighbour[] {
  const query = values[queryId];
  if (!Number.isInteger(queryId) || !query) throw new RangeError(`Token ID ${queryId} is not in the table`);
  if (!Number.isInteger(k) || k < 1) throw new RangeError("k must be a positive whole number");
  const scored: Neighbour[] = [];
  values.forEach((row, id) => {
    if (id === queryId) return;
    const result = analyseVectors(query, row);
    if (result.ok && result.cosine.defined) {
      scored.push({ id, token: vocabulary[id] ?? `#${id}`, cosine: result.cosine.value, degrees: result.cosine.degrees });
    }
  });
  return scored.sort((a, b) => b.cosine - a.cosine || a.id - b.id).slice(0, k);
}
