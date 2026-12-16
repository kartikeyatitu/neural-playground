/**
 * The complete path from tokens to attention scores for one attention head (Implement lesson 10):
 *
 *   token → token ID → embedding row E[id]
 *     → learned / sinusoidal: X = E + P          (position added to the input)
 *     → Q = X · Wq,  K = X · Wk                   (learned projections, d_model → d_k)
 *     → RoPE: rotate q at its position, k at its   (position applied inside attention)
 *     → score = q · k / √d_k
 *
 * A model normally uses one positional method. "none" shows what attention receives without
 * any. Softmax, value vectors and the attention output belong to self-attention (Module 04)
 * and are not computed here. Every intermediate value is returned so it can be displayed.
 */
import { vectorTimesMatrix, type Matrix } from "../embeddings/vector-math";
import { PositionalError } from "./errors";
import { lookupPosition } from "./learned";
import { applyRoPE, calculateAttentionScore, type RopeOptions } from "./rope";
import { createPositionalEncodingMatrix } from "./sinusoidal";
import { assertDimension, assertFiniteVector, assertSequenceLength } from "./validate";
import { addPositionalEncodings } from "./vectors";

export const POSITION_METHODS = ["none", "learned", "sinusoidal", "rope"] as const;
export type PositionMethod = (typeof POSITION_METHODS)[number];

export function isPositionMethod(value: string): value is PositionMethod {
  return (POSITION_METHODS as readonly string[]).includes(value);
}

/** The fixed parts of the pipeline: a vocabulary with its embedding table, and the projections. */
export interface PipelineModel {
  /** Token ID i is vocabulary[i], and its embedding is row i of `embeddings`. */
  vocabulary: readonly string[];
  embeddings: Matrix;
  /** d_model × d_k query and key projections. */
  wq: Matrix;
  wk: Matrix;
  /** Used only by the "learned" method; its row count is the maximum sequence length. */
  learnedTable: Matrix;
}

export interface PipelineResult {
  method: PositionMethod;
  tokens: string[];
  ids: number[];
  /** E: one embedding row per token. */
  embeddings: number[][];
  /** The vectors added to E (learned or sinusoidal), or null when nothing is added. */
  positions: number[][] | null;
  /** X: what the attention layer receives. Equal to E for "none" and "rope". */
  inputs: number[][];
  /** Q = X · Wq and K = X · Wk, before any rotation. */
  queries: number[][];
  keys: number[][];
  /** For "rope": row i of Q and K rotated for position i. Otherwise null. */
  rotatedQueries: number[][] | null;
  rotatedKeys: number[][] | null;
  /** scores[i][j] = qᵢ · kⱼ / √d_k, using the rotated vectors for RoPE. */
  scores: number[][];
  dModel: number;
  dK: number;
}

// #region token-ids
/** Each token's ID: its index in the vocabulary. Unknown tokens are refused, not skipped. */
export function tokenIds(tokens: readonly string[], vocabulary: readonly string[]): number[] {
  if (tokens.length === 0) throw new PositionalError("empty-sequence", "There are no tokens.");
  assertSequenceLength(tokens.length);
  return tokens.map((token) => {
    const id = vocabulary.indexOf(token);
    if (id === -1) throw new PositionalError("unknown-token", `“${token}” is not in the vocabulary.`);
    return id;
  });
}
// #endregion

// #region project-rows
/**
 * X · W for a sequence: every row x (d_model numbers) times W (d_model × d_k) gives a row of
 * d_k numbers. This is how queries and keys are made from the inputs.
 */
export function projectRows(inputs: Matrix, weights: Matrix): number[][] {
  if (inputs.length === 0) throw new PositionalError("empty-sequence", "There are no input vectors to project.");
  const dK = weights[0]?.length ?? 0;
  assertDimension(dK);
  for (const row of weights) {
    assertFiniteVector(row, "A weight row");
    if (row.length !== dK) throw new PositionalError("length-mismatch", "Every row of the weight matrix must have the same width.");
  }
  return inputs.map((x) => {
    assertFiniteVector(x, "An input vector");
    if (x.length !== weights.length) {
      throw new PositionalError("length-mismatch", `An input of ${x.length} numbers needs a weight matrix with ${x.length} rows, not ${weights.length}.`);
    }
    return vectorTimesMatrix(x, weights);
  });
}
// #endregion

// #region score-matrix
/** scores[i][j] = qᵢ · kⱼ / √d_k: how strongly query i matches key j, before softmax. */
export function scoreMatrix(queries: Matrix, keys: Matrix): number[][] {
  return queries.map((query) => keys.map((key) => calculateAttentionScore(query, key, { scaled: true })));
}
// #endregion

// #region positional-pipeline
/** Runs the whole pipeline for one positional method and returns every intermediate value. */
export function runPositionalPipeline(tokens: readonly string[], model: PipelineModel, method: PositionMethod, rope: RopeOptions = {}): PipelineResult {
  const ids = tokenIds(tokens, model.vocabulary);
  const embeddings = ids.map((id) => {
    const row = model.embeddings[id];
    if (!row) throw new PositionalError("length-mismatch", `The embedding table has no row for token ID ${id}.`);
    return [...row];
  });
  const dModel = embeddings[0]?.length ?? 0;

  // Learned and sinusoidal: add a position vector to each token's embedding, before attention.
  let positions: number[][] | null = null;
  if (method === "learned") positions = ids.map((_, p) => [...lookupPosition(model.learnedTable, p)]);
  if (method === "sinusoidal") positions = createPositionalEncodingMatrix(ids.length, dModel);
  const inputs = positions ? addPositionalEncodings(embeddings, positions) : embeddings;

  // Queries and keys come from the inputs through the learned projections.
  const queries = projectRows(inputs, model.wq);
  const keys = projectRows(inputs, model.wk);

  // RoPE: rotate query i and key j for their own positions, inside attention.
  const rotatedQueries = method === "rope" ? queries.map((q, i) => applyRoPE(q, i, rope)) : null;
  const rotatedKeys = method === "rope" ? keys.map((k, j) => applyRoPE(k, j, rope)) : null;

  return {
    method,
    tokens: [...tokens],
    ids,
    embeddings,
    positions,
    inputs,
    queries,
    keys,
    rotatedQueries,
    rotatedKeys,
    scores: scoreMatrix(rotatedQueries ?? queries, rotatedKeys ?? keys),
    dModel,
    dK: queries[0]?.length ?? 0,
  };
}
// #endregion
