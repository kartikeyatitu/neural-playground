/**
 * Rotary Position Embedding (RoPE), from "RoFormer: Enhanced Transformer with Rotary Position
 * Embedding" (Su et al., 2021).
 *
 * A d-dimensional query or key (d even) is split into d/2 pairs. Pair i at position m is
 * rotated by the angle m·θᵢ, with θᵢ = base^(−2i/d) for i = 0 … d/2 − 1 (base = 10000; the
 * paper writes the same values with i counted from 1, as 10000^(−2(i−1)/d)):
 *
 *   [x′, y′] = [x·cos(mθᵢ) − y·sin(mθᵢ),  x·sin(mθᵢ) + y·cos(mθᵢ)]
 *
 * Which coordinates form a pair is a layout convention:
 * - "interleaved": pair i = (x₂ᵢ, x₂ᵢ₊₁), neighbouring coordinates, as written in the paper.
 * - "split-half":  pair i = (xᵢ, xᵢ₊d/2), first half with second half, as in GPT-NeoX-style
 *   code that uses a `rotate_half` helper.
 * The two give identical attention scores once the coordinates are permuted to match
 * (see `toSplitHalfLayout`); they are the same mathematics stored in a different order.
 *
 * RoPE is applied to queries and keys inside attention. It adds nothing to the token
 * embeddings and is not applied to values.
 */
import { dot, type Vector } from "../embeddings/vector-math";
import { PositionalError } from "./errors";
import {
  DEFAULT_BASE,
  assertBase,
  assertEvenDimension,
  assertFiniteVector,
  assertPosition,
  assertSameLength,
} from "./validate";

export type RopePairing = "interleaved" | "split-half";

export interface RopeOptions {
  base?: number;
  pairing?: RopePairing;
}

// #region rotate-vector-pair
/** Rotates the point (x, y) anticlockwise by `theta` radians. */
export function rotateVectorPair(x: number, y: number, theta: number): [number, number] {
  if (![x, y, theta].every(Number.isFinite)) {
    throw new PositionalError("non-finite", "The pair and the angle must be finite numbers.");
  }
  const cos = Math.cos(theta);
  const sin = Math.sin(theta);
  return [x * cos - y * sin, x * sin + y * cos];
}
// #endregion

// #region rope-frequencies
/** θᵢ = base^(−2i/d) for each of the d/2 pairs, in radians per position. */
export function ropeFrequencies(d: number, base = DEFAULT_BASE): number[] {
  assertEvenDimension(d);
  assertBase(base);
  return Array.from({ length: d / 2 }, (_, i) => base ** ((-2 * i) / d));
}
// #endregion

// #region rope-angles
/** The rotation angle of every pair at `position`: m·θᵢ. */
export function ropeAngles(position: number, d: number, base = DEFAULT_BASE): number[] {
  assertPosition(position);
  return ropeFrequencies(d, base).map((theta) => position * theta);
}
// #endregion

// #region rope-pairs
/** The coordinate indices of each pair under a layout convention. */
export function ropePairs(d: number, pairing: RopePairing = "interleaved"): [number, number][] {
  assertEvenDimension(d);
  const half = d / 2;
  return Array.from({ length: half }, (_, i): [number, number] => (pairing === "interleaved" ? [2 * i, 2 * i + 1] : [i, i + half]));
}
// #endregion

// #region apply-rope
/** The vector rotated for `position`: every pair turned by its own angle. Length is unchanged. */
export function applyRoPE(v: Vector, position: number, { base = DEFAULT_BASE, pairing = "interleaved" }: RopeOptions = {}): number[] {
  assertFiniteVector(v);
  assertEvenDimension(v.length);
  const angles = ropeAngles(position, v.length, base);
  const rotated = [...v];
  ropePairs(v.length, pairing).forEach(([a, b], i) => {
    const [x, y] = rotateVectorPair(v[a] ?? 0, v[b] ?? 0, angles[i] ?? 0);
    rotated[a] = x;
    rotated[b] = y;
  });
  return rotated;
}
// #endregion

// #region apply-rope-query-key
/** A query at position m and a key at position n, each rotated for its own position. */
export function applyRoPEToQueryKey(
  query: Vector,
  key: Vector,
  queryPosition: number,
  keyPosition: number,
  options: RopeOptions = {},
): { query: number[]; key: number[] } {
  assertSameLength(query, key);
  return { query: applyRoPE(query, queryPosition, options), key: applyRoPE(key, keyPosition, options) };
}
// #endregion

// #region attention-score
/** The attention score q · k, divided by √d when `scaled` (scaled dot-product attention). */
export function calculateAttentionScore(query: Vector, key: Vector, { scaled = false }: { scaled?: boolean } = {}): number {
  assertFiniteVector(query, "The query");
  assertFiniteVector(key, "The key");
  assertSameLength(query, key);
  const score = dot(query, key);
  return scaled ? score / Math.sqrt(query.length) : score;
}
// #endregion

// #region rope-attention-score
/** The score after RoPE: depends on the positions only through n − m. */
export function ropeAttentionScore(
  query: Vector,
  key: Vector,
  queryPosition: number,
  keyPosition: number,
  options: RopeOptions & { scaled?: boolean } = {},
): number {
  const rotated = applyRoPEToQueryKey(query, key, queryPosition, keyPosition, options);
  return calculateAttentionScore(rotated.query, rotated.key, { scaled: options.scaled ?? false });
}
// #endregion

// #region split-half-layout
/**
 * Reorders an interleaved vector [x₀, x₁, x₂, x₃, …] into split-half layout
 * [x₀, x₂, …, x₁, x₃, …], so pair i moves from (2i, 2i + 1) to (i, i + d/2).
 */
export function toSplitHalfLayout(v: Vector): number[] {
  assertEvenDimension(v.length);
  return [...v.filter((_, i) => i % 2 === 0), ...v.filter((_, i) => i % 2 === 1)];
}
// #endregion

export interface RopePairWorking {
  pair: number;
  /** Coordinate indices of this pair under the chosen layout. */
  indices: [number, number];
  theta: number;
  queryAngle: number;
  keyAngle: number;
  queryBefore: [number, number];
  queryAfter: [number, number];
  keyBefore: [number, number];
  keyAfter: [number, number];
  /** This pair's share of the score: q′_pair · k′_pair. The pairs' shares add up to the score. */
  contribution: number;
}

export interface RopeWorking {
  pairs: RopePairWorking[];
  query: number[];
  key: number[];
  /** q · k before any rotation. */
  plainScore: number;
  /** q′ · k′ after rotating q for position m and k for position n. */
  score: number;
  offset: number;
}

/** Every pair's rotation and score contribution for a query at m and a key at n. */
export function ropeWorking(
  query: Vector,
  key: Vector,
  queryPosition: number,
  keyPosition: number,
  { base = DEFAULT_BASE, pairing = "interleaved" }: RopeOptions = {},
): RopeWorking {
  const rotated = applyRoPEToQueryKey(query, key, queryPosition, keyPosition, { base, pairing });
  const thetas = ropeFrequencies(query.length, base);
  const pairs = ropePairs(query.length, pairing).map(([a, b], i): RopePairWorking => {
    const queryAfter: [number, number] = [rotated.query[a] ?? 0, rotated.query[b] ?? 0];
    const keyAfter: [number, number] = [rotated.key[a] ?? 0, rotated.key[b] ?? 0];
    return {
      pair: i,
      indices: [a, b],
      theta: thetas[i] ?? 0,
      queryAngle: queryPosition * (thetas[i] ?? 0),
      keyAngle: keyPosition * (thetas[i] ?? 0),
      queryBefore: [query[a] ?? 0, query[b] ?? 0],
      queryAfter,
      keyBefore: [key[a] ?? 0, key[b] ?? 0],
      keyAfter,
      contribution: queryAfter[0] * keyAfter[0] + queryAfter[1] * keyAfter[1],
    };
  });
  return {
    pairs,
    query: rotated.query,
    key: rotated.key,
    plainScore: calculateAttentionScore(query, key),
    score: calculateAttentionScore(rotated.query, rotated.key),
    offset: keyPosition - queryPosition,
  };
}

// #region scores-match
/** Whether two scores agree up to floating-point rounding. */
export function scoresMatch(a: number, b: number, tolerance = 1e-9): boolean {
  return Math.abs(a - b) <= tolerance * Math.max(1, Math.abs(a), Math.abs(b));
}
// #endregion

// #region rope-shift-check
export interface ShiftCheck {
  /** n − m: how far the key sits after the query. */
  offset: number;
  score: number;
  /** The score with both positions moved by `shift`. */
  shiftedScore: number;
  /** |score − shiftedScore|: zero in exact arithmetic, a rounding error in floating point. */
  difference: number;
  matches: boolean;
}

/**
 * The RoPE score for a query at m and a key at n, and again with both moved by `shift`.
 * In exact arithmetic the two are equal (they depend only on n − m); in floating point they
 * can differ in the last digits, so they are compared with `scoresMatch`, not `===`.
 */
export function ropeShiftCheck(
  query: Vector,
  key: Vector,
  queryPosition: number,
  keyPosition: number,
  shift: number,
  options: RopeOptions & { scaled?: boolean } = {},
): ShiftCheck {
  assertPosition(shift);
  const score = ropeAttentionScore(query, key, queryPosition, keyPosition, options);
  const shiftedScore = ropeAttentionScore(query, key, queryPosition + shift, keyPosition + shift, options);
  return {
    offset: keyPosition - queryPosition,
    score,
    shiftedScore,
    difference: Math.abs(score - shiftedScore),
    matches: scoresMatch(score, shiftedScore),
  };
}
// #endregion
