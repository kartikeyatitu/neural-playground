/**
 * Candidate implementations for the "find the correct implementation" exercises in lessons
 * 2–7. Exactly one candidate per exercise is correct; the others contain realistic bugs.
 * Each `// #region` is shown on the page and is the code that actually runs.
 */
import { add, cosine, dot, norm, scale, subtract, type Matrix, type Vector } from "../embeddings/vector-math";
import { tokenizeToy } from "../embeddings/lookup";
import type { EmbeddingMatrix } from "./matrix";

// ── Lesson 2: reading a row ──────────────────────────────────────────────────

// #region get-row-v1
export function getRowV1(matrix: EmbeddingMatrix, id: number): Vector {
  if (!Number.isInteger(id) || id < 0 || id > matrix.values.length) throw new RangeError(`Token ID ${id} is out of range`);
  return matrix.values[id] as Vector;
}
// #endregion

// #region get-row-v2
export function getRowV2(matrix: EmbeddingMatrix, id: number): Vector {
  if (!Number.isInteger(id) || id < 0 || id >= matrix.values.length) throw new RangeError(`Token ID ${id} is out of range`);
  return matrix.values[id] as Vector;
}
// #endregion

// #region get-row-v3
export function getRowV3(matrix: EmbeddingMatrix, id: number): Vector {
  const row = matrix.values[id - 1];
  if (!row) throw new RangeError(`Token ID ${id} is out of range`);
  return row;
}
// #endregion

// ── Lesson 3: looking up a sequence ─────────────────────────────────────────

// #region lookup-v1
export function lookupV1(matrix: EmbeddingMatrix, ids: readonly number[]): Vector[] {
  const unique = ids.filter((id, i) => ids.indexOf(id) === i);
  return unique.map((id) => matrix.values[id] as Vector);
}
// #endregion

// #region lookup-v2
export function lookupV2(matrix: EmbeddingMatrix, ids: readonly number[]): Vector[] {
  return [...ids].sort((a, b) => a - b).map((id) => matrix.values[id] as Vector);
}
// #endregion

// #region lookup-v3
export function lookupV3(matrix: EmbeddingMatrix, ids: readonly number[]): Vector[] {
  return ids.map((id) => {
    const row = matrix.values[id];
    if (!Number.isInteger(id) || !row) throw new RangeError(`Token ID ${id} is out of range`);
    return row;
  });
}
// #endregion

// ── Lesson 4: ranking neighbours ────────────────────────────────────────────

// #region rank-v1
export function rankV1(vocabulary: readonly string[], values: Matrix, queryId: number, k: number): string[] {
  const query = values[queryId] ?? [];
  return values
    .map((row, id) => ({ id, score: id === queryId || norm(row) === 0 ? null : dot(query, row) }))
    .filter((entry): entry is { id: number; score: number } => entry.score !== null)
    .sort((a, b) => b.score - a.score || a.id - b.id)
    .slice(0, k)
    .map((entry) => vocabulary[entry.id] ?? "");
}
// #endregion

// #region rank-v2
export function rankV2(vocabulary: readonly string[], values: Matrix, queryId: number, k: number): string[] {
  const query = values[queryId] ?? [];
  return values
    .map((row, id) => ({ id, score: norm(row) === 0 ? null : cosine(query, row) }))
    .filter((entry): entry is { id: number; score: number } => entry.score !== null)
    .sort((a, b) => b.score - a.score || a.id - b.id)
    .slice(0, k)
    .map((entry) => vocabulary[entry.id] ?? "");
}
// #endregion

// #region rank-v3
export function rankV3(vocabulary: readonly string[], values: Matrix, queryId: number, k: number): string[] {
  const query = values[queryId] ?? [];
  return values
    .map((row, id) => ({ id, score: id === queryId || norm(row) === 0 ? null : cosine(query, row) }))
    .filter((entry): entry is { id: number; score: number } => entry.score !== null)
    .sort((a, b) => b.score - a.score || a.id - b.id)
    .slice(0, k)
    .map((entry) => vocabulary[entry.id] ?? "");
}
// #endregion

// ── Lesson 5: one gradient-descent update ───────────────────────────────────

// #region update-v1
export function updateV1(embedding: Vector, gradient: Vector, learningRate: number): number[] {
  return add(embedding, scale(gradient, learningRate));
}
// #endregion

// #region update-v2
export function updateV2(embedding: Vector, gradient: Vector, learningRate: number): number[] {
  return subtract(embedding, scale(gradient, learningRate));
}
// #endregion

// #region update-v3
export function updateV3(embedding: Vector, gradient: Vector, learningRate: number): number[] {
  void learningRate;
  return subtract(embedding, gradient);
}
// #endregion

// ── Lesson 6: adding positions ──────────────────────────────────────────────

// #region positions-v1
export function positionsV1(tokenRows: Matrix, positionTable: Matrix): number[][] {
  if (tokenRows.length > positionTable.length) throw new RangeError("Sequence longer than the position table");
  return tokenRows.map((row, i) => add(row, positionTable[i] ?? []));
}
// #endregion

// #region positions-v2
export function positionsV2(tokenRows: Matrix, positionTable: Matrix): number[][] {
  return tokenRows.map((row) => add(row, positionTable[0] ?? []));
}
// #endregion

// #region positions-v3
export function positionsV3(tokenRows: Matrix, positionTable: Matrix): number[][] {
  return tokenRows.map((row, i) => [...row, ...(positionTable[i] ?? [])]);
}
// #endregion

// ── Lesson 7: the whole pipeline ────────────────────────────────────────────

// #region pipeline-v1
export function pipelineV1(matrix: EmbeddingMatrix, positionTable: Matrix, text: string): number[][] {
  const ids = tokenizeToy(text, matrix.vocabulary).tokens.map((t) => {
    if (t.id === null) throw new RangeError(`Unknown token “${t.text}”`);
    return t.id;
  });
  return ids.map((id, position) => add(matrix.values[id + position] ?? [], positionTable[position] ?? []));
}
// #endregion

// #region pipeline-v2
export function pipelineV2(matrix: EmbeddingMatrix, positionTable: Matrix, text: string): number[][] {
  void positionTable;
  const ids = tokenizeToy(text, matrix.vocabulary).tokens.map((t) => {
    if (t.id === null) throw new RangeError(`Unknown token “${t.text}”`);
    return t.id;
  });
  return ids.map((id) => [...(matrix.values[id] ?? [])]);
}
// #endregion

// #region pipeline-v3
export function pipelineV3(matrix: EmbeddingMatrix, positionTable: Matrix, text: string): number[][] {
  const ids = tokenizeToy(text, matrix.vocabulary).tokens.map((t) => {
    if (t.id === null) throw new RangeError(`Unknown token “${t.text}”`);
    return t.id;
  });
  if (ids.length > positionTable.length) throw new RangeError("Sequence longer than the position table");
  return ids.map((id, position) => add(matrix.values[id] ?? [], positionTable[position] ?? []));
}
// #endregion
