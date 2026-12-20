/**
 * Multi-head attention: h attention heads run side by side on the same input, each with its own
 * learned projections, and their outputs are joined and mixed by one more projection:
 *
 *   head_i = Attention(X·Wq_i, X·Wk_i, X·Wv_i)
 *   MultiHead(X) = Concat(head_1, …, head_h) · W_O
 *
 * Nothing here repeats single-head mathematics. The pipeline is assembled from the tested
 * single-head functions:
 *
 *   addPositions (once, on X) → createQueryKeyValue (one packed projection) → splitHeads →
 *   applyRotaryPositions (per head; RoPE only) → scaledDotProductAttention (per head) →
 *   concatenateHeads → linearProjection with W_O
 *
 * Every head receives the same mask, so a query that may attend to nothing is fully masked in
 * every head: its head outputs are all 0, and after W_O its output is b_O (or 0 without a bias).
 */
import type { Matrix, Vector } from "../embeddings/vector-math";
import { AttentionError } from "./errors";
import { MAX_ATTENTION_HEADS } from "./limits";
import { createQueryKeyValue, linearProjection } from "./projection";
import { scaledDotProductAttention } from "./scaled-dot-product";
import { addPositions, applyRotaryPositions } from "./self-attention";
import type { AttentionOptions, AttentionResult, PositionOption, ProjectionWeights, QueryKeyValue } from "./types";
import { assertDimension, assertEntries, assertMatrix, assertMatrixShape, assertSequenceLength, assertVector } from "./validate";

// #region multi-head-types
/**
 * The dimensions of multi-head attention. d_k and d_v are PER HEAD. When either is left out, d_model
 * must divide evenly by `heads` and the missing value becomes d_model / heads (the usual choice,
 * which keeps the total width h·d_v equal to d_model). When given, they need not divide d_model.
 */
export interface MultiHeadConfig {
  dModel: number;
  heads: number;
  dK?: number;
  dV?: number;
}

/** A MultiHeadConfig with every dimension decided. */
export interface ResolvedMultiHeadConfig {
  dModel: number;
  heads: number;
  dK: number;
  dV: number;
}

/**
 * The learned weights of multi-head attention, PACKED the way PyTorch's nn.MultiheadAttention
 * stores its in-projection: head i owns columns i·d_k … (i+1)·d_k − 1 of Wq and Wk, and columns
 * i·d_v … (i+1)·d_v − 1 of Wv. One packed product X·Wq therefore computes every head's queries at
 * once, and is exactly the same as h separate products X·Wq_i (see headWeights).
 */
export interface MultiHeadWeights {
  /** [d_model, h·d_k] */
  wq: Matrix;
  /** [d_model, h·d_k] */
  wk: Matrix;
  /** [d_model, h·d_v] */
  wv: Matrix;
  /** W_O [h·d_v, d_model]: mixes the concatenated head outputs back to the model width. */
  wo: Matrix;
  /** [h·d_k] */
  bq?: Vector;
  /** [h·d_k] */
  bk?: Vector;
  /** [h·d_v] */
  bv?: Vector;
  /** [d_model] */
  bo?: Vector;
}

/** Options for multiHeadAttention: the single-head options, applied identically to every head, plus one position method. */
export interface MultiHeadOptions extends AttentionOptions {
  /** Default { method: "none" }. Added once before the projections, or (RoPE) applied to each head's Q and K. */
  position?: PositionOption;
}
// #endregion

// #region multi-head-result
/** One head's attention: scaled dot-product attention on that head's slice of Q, K and V. */
export interface MultiHeadHeadResult extends AttentionResult {
  /** 0-based head index. */
  head: number;
  /** Q_i [n, d_k] before any rotation. */
  query: number[][];
  /** K_i [n, d_k] before any rotation. */
  key: number[][];
  /** V_i [n, d_v] */
  value: number[][];
  /** For RoPE: Q_i and K_i after rotation (the vectors actually scored). Otherwise null. */
  rotatedQuery: number[][] | null;
  rotatedKey: number[][] | null;
}

export interface MultiHeadResult {
  method: PositionOption["method"];
  /** The token embeddings before any position was added, [n, d_model]. */
  embeddings: number[][];
  /** The position vectors added (learned, sinusoidal), or null. */
  positions: number[][] | null;
  /** X: the embeddings after positions were added, [n, d_model]. */
  input: number[][];
  /** The packed projections: Q, K [n, h·d_k], V [n, h·d_v]. */
  projected: QueryKeyValue;
  heads: MultiHeadHeadResult[];
  /** Concat(head_1 … head_h), [n, h·d_v]. */
  concatenated: number[][];
  /** Concat(…)·W_O (+ b_O), [n, d_model]. */
  output: number[][];
  /** The same for every head, because every head uses the same mask. */
  fullyMaskedRows: boolean[];
  config: ResolvedMultiHeadConfig;
}
// #endregion

const copyRows = (matrix: Matrix): number[][] => matrix.map((row) => [...row]);

function assertWhole(value: number, name: string): void {
  if (!Number.isSafeInteger(value) || value < 1) {
    throw new AttentionError("invalid-dimension", `${name} must be a whole number of at least 1, not ${value}.`);
  }
}

// #region resolve-multi-head-config
/**
 * Decides d_k and d_v per head, with no size limits (so cost formulas can describe full-size
 * models). Left-out dimensions become d_model / heads, which requires d_model to divide evenly.
 */
export function resolveMultiHeadConfig(config: MultiHeadConfig): ResolvedMultiHeadConfig {
  const { dModel, heads } = config;
  assertWhole(dModel, "d_model");
  if (!Number.isSafeInteger(heads) || heads < 1) {
    throw new AttentionError("invalid-heads", `The number of heads must be a whole number of at least 1, not ${heads}.`);
  }
  if ((config.dK === undefined || config.dV === undefined) && dModel % heads !== 0) {
    throw new AttentionError(
      "invalid-heads",
      `d_model (${dModel}) does not divide evenly into ${heads} heads, so d_k and d_v cannot default to d_model / heads. Choose a head count that divides ${dModel}, or give d_k and d_v explicitly.`,
    );
  }
  const dK = config.dK ?? dModel / heads;
  const dV = config.dV ?? dModel / heads;
  assertWhole(dK, "d_k");
  assertWhole(dV, "d_v");
  return { dModel, heads, dK, dV };
}
// #endregion

// #region validate-multi-head-config
/** resolveMultiHeadConfig plus this library's limits: at most 64 heads and 1024 columns in any matrix. */
export function validateMultiHeadConfig(config: MultiHeadConfig): ResolvedMultiHeadConfig {
  const resolved = resolveMultiHeadConfig(config);
  if (resolved.heads > MAX_ATTENTION_HEADS) {
    throw new AttentionError("invalid-heads", `This library accepts at most ${MAX_ATTENTION_HEADS} heads, not ${resolved.heads}.`);
  }
  assertDimension(resolved.dModel, "d_model");
  assertDimension(resolved.dK, "d_k");
  assertDimension(resolved.dV, "d_v");
  assertDimension(resolved.heads * resolved.dK, "The packed query width h·d_k");
  assertDimension(resolved.heads * resolved.dV, "The packed value width h·d_v");
  return resolved;
}
// #endregion

// #region split-heads
/**
 * [n, h·d] → h matrices of [n, d]: head i takes columns i·d … (i+1)·d − 1 of every row.
 * No numbers change; the packed projection is only cut into one slice per head.
 */
export function splitHeads(packed: Matrix, heads: number): number[][][] {
  const { columns } = assertMatrixShape(packed, "The packed matrix");
  if (!Number.isSafeInteger(heads) || heads < 1 || heads > MAX_ATTENTION_HEADS) {
    throw new AttentionError("invalid-heads", `The number of heads must be a whole number from 1 to ${MAX_ATTENTION_HEADS}, not ${heads}.`);
  }
  if (columns % heads !== 0) {
    throw new AttentionError("shape-mismatch", `${columns} columns cannot be split evenly into ${heads} heads.`);
  }
  const width = columns / heads;
  return Array.from({ length: heads }, (_, head) => packed.map((row) => row.slice(head * width, (head + 1) * width)));
}
// #endregion

// #region concatenate-heads
/**
 * h matrices of [n, d] → [n, h·d]: row i is head 1's row i, then head 2's row i, and so on.
 * The inverse of splitHeads. Every head must have the same shape.
 */
export function concatenateHeads(heads: readonly Matrix[]): number[][] {
  const first = heads[0];
  if (first === undefined) throw new AttentionError("invalid-heads", "There must be at least one head to concatenate.");
  if (heads.length > MAX_ATTENTION_HEADS) {
    throw new AttentionError("invalid-heads", `This library accepts at most ${MAX_ATTENTION_HEADS} heads, not ${heads.length}.`);
  }
  const shape = assertMatrixShape(first, "Head 1");
  heads.forEach((head, i) => {
    const s = assertMatrixShape(head, `Head ${i + 1}`);
    if (s.rows !== shape.rows || s.columns !== shape.columns) {
      throw new AttentionError(
        "shape-mismatch",
        `Every head must be ${shape.rows} × ${shape.columns} to be concatenated; head ${i + 1} is ${s.rows} × ${s.columns}.`,
      );
    }
  });
  assertDimension(heads.length * shape.columns, "The concatenated width h·d");
  return first.map((_, row) => heads.flatMap((head) => head[row] ?? []));
}
// #endregion

function assertWeightShape(matrix: Matrix, name: string, rows: number, columns: number): void {
  const s = assertMatrix(matrix, name);
  if (s.rows !== rows || s.columns !== columns) {
    throw new AttentionError("shape-mismatch", `${name} must be ${rows} × ${columns}, not ${s.rows} × ${s.columns}.`);
  }
}

function assertBiasLength(bias: Vector | undefined, name: string, length: number): void {
  if (bias === undefined) return;
  assertVector(bias, name);
  if (bias.length !== length) throw new AttentionError("shape-mismatch", `${name} must have ${length} values, not ${bias.length}.`);
}

// #region assert-multi-head-weights
/** Wq, Wk [d_model, h·d_k], Wv [d_model, h·d_v], W_O [h·d_v, d_model], and biases of matching length. */
export function assertMultiHeadWeights(weights: MultiHeadWeights, config: ResolvedMultiHeadConfig): void {
  const { dModel, heads, dK, dV } = config;
  assertWeightShape(weights.wq, "Wq", dModel, heads * dK);
  assertWeightShape(weights.wk, "Wk", dModel, heads * dK);
  assertWeightShape(weights.wv, "Wv", dModel, heads * dV);
  assertWeightShape(weights.wo, "W_O", heads * dV, dModel);
  assertBiasLength(weights.bq, "bq", heads * dK);
  assertBiasLength(weights.bk, "bk", heads * dK);
  assertBiasLength(weights.bv, "bv", heads * dV);
  assertBiasLength(weights.bo, "b_O", dModel);
}
// #endregion

const columnsOf = (matrix: Matrix, start: number, width: number): number[][] => matrix.map((row) => row.slice(start, start + width));

// #region head-weights
/**
 * Head i's own projections, cut from the packed weights: Wq_i, Wk_i [d_model, d_k], Wv_i [d_model, d_v].
 * selfAttention(X, headWeights(w, config, i)) computes exactly the same head as multiHeadAttention.
 */
export function headWeights(weights: MultiHeadWeights, config: MultiHeadConfig, head: number): ProjectionWeights {
  const resolved = validateMultiHeadConfig(config);
  assertMultiHeadWeights(weights, resolved);
  if (!Number.isInteger(head) || head < 0 || head >= resolved.heads) {
    throw new AttentionError("invalid-heads", `Head must be a whole number from 0 to ${resolved.heads - 1}, not ${head}.`);
  }
  const { dK, dV } = resolved;
  return {
    wq: columnsOf(weights.wq, head * dK, dK),
    wk: columnsOf(weights.wk, head * dK, dK),
    wv: columnsOf(weights.wv, head * dV, dV),
    ...(weights.bq ? { bq: weights.bq.slice(head * dK, (head + 1) * dK) } : {}),
    ...(weights.bk ? { bk: weights.bk.slice(head * dK, (head + 1) * dK) } : {}),
    ...(weights.bv ? { bv: weights.bv.slice(head * dV, (head + 1) * dV) } : {}),
  };
}
// #endregion

// #region multi-head-attention
/**
 * Multi-head self-attention on token embeddings [n, d_model] (no position added yet).
 * Output [n, d_model]. Every check runs before any matrix is computed.
 */
export function multiHeadAttention(
  embeddings: Matrix,
  weights: MultiHeadWeights,
  config: MultiHeadConfig,
  options: MultiHeadOptions = {},
): MultiHeadResult {
  const resolved = validateMultiHeadConfig(config);
  const { heads, dK } = resolved;
  const e = assertMatrix(embeddings, "The embeddings");
  assertSequenceLength(e.rows, "The embeddings");
  if (e.columns !== resolved.dModel) {
    throw new AttentionError("shape-mismatch", `Each embedding must have d_model = ${resolved.dModel} values, not ${e.columns}.`);
  }
  assertMultiHeadWeights(weights, resolved);
  assertEntries(heads * e.rows, e.rows, "The attention matrices of all heads");
  const position = options.position ?? { method: "none" };
  if (position.method === "rope" && dK % 2 !== 0) {
    throw new AttentionError("invalid-dimension", `RoPE rotates pairs of coordinates, so each head's d_k must be even, not ${dK}.`);
  }

  const { input, positions } = addPositions(embeddings, position); //            1. once, before projecting
  const projected = createQueryKeyValue(input, {
    wq: weights.wq,
    wk: weights.wk,
    wv: weights.wv,
    ...(weights.bq ? { bq: weights.bq } : {}),
    ...(weights.bk ? { bk: weights.bk } : {}),
    ...(weights.bv ? { bv: weights.bv } : {}),
  }); //                                                                         2. one packed projection
  const queries = splitHeads(projected.query, heads); //                         3. h × [n, d_k]
  const keys = splitHeads(projected.key, heads);
  const values = splitHeads(projected.value, heads); //                             h × [n, d_v]

  const headResults: MultiHeadHeadResult[] = queries.map((query, head) => {
    const key = keys[head] ?? [];
    const value = values[head] ?? [];
    const rotated = applyRotaryPositions(query, key, position); //               4. RoPE per head, else null
    const attention = scaledDotProductAttention(rotated?.query ?? query, rotated?.key ?? key, value, options); // 5. same mask for every head
    return { ...attention, head, query, key, value, rotatedQuery: rotated?.query ?? null, rotatedKey: rotated?.key ?? null };
  });

  const concatenated = concatenateHeads(headResults.map((result) => result.output)); // 6. [n, h·d_v]
  const output = linearProjection(concatenated, weights.wo, weights.bo); //            7. [n, d_model]

  return {
    method: position.method,
    embeddings: copyRows(embeddings),
    positions,
    input,
    projected,
    heads: headResults,
    concatenated,
    output,
    fullyMaskedRows: headResults[0]?.fullyMaskedRows ?? [],
    config: resolved,
  };
}
// #endregion
