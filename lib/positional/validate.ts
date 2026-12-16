/**
 * Input checks shared by the positional-information functions. Each throws a PositionalError
 * naming the problem, so callers (lessons, explorers, tests) can show a precise reason.
 */
import type { Vector } from "../embeddings/vector-math";
import { PositionalError } from "./errors";

/** The base of the original Transformer's sinusoids and of RoFormer's rotation frequencies. */
export const DEFAULT_BASE = 10_000;

/** Longest sequence these educational functions will build a full table for. */
export const MAX_SEQUENCE_LENGTH = 4096;

/** Widest model dimension these educational functions accept, to keep every table small enough to build in a browser. */
export const MAX_DIMENSION = 16_384;

/** A model dimension: a whole number from 1 to MAX_DIMENSION. */
export function assertDimension(d: number): void {
  if (!Number.isInteger(d) || d < 1) {
    throw new PositionalError("invalid-dimension", `The dimension must be a whole number of at least 1, not ${d}.`);
  }
  if (d > MAX_DIMENSION) {
    throw new PositionalError("invalid-dimension", `Use a dimension of at most ${MAX_DIMENSION}, not ${d}.`);
  }
}

/** A dimension that splits into pairs, as rotations need. */
export function assertEvenDimension(d: number): void {
  assertDimension(d);
  if (d % 2 !== 0) {
    throw new PositionalError("odd-dimension", `Rotations act on pairs of coordinates, so the dimension must be even, not ${d}.`);
  }
}

/** A position index: 0, 1, 2, … */
export function assertPosition(position: number): void {
  if (!Number.isInteger(position) || position < 0) {
    throw new PositionalError("invalid-position", `A position is a whole number from 0 upwards, not ${position}.`);
  }
}

/** The frequency base must be finite and above 1, so frequencies fall as the dimension index rises. */
export function assertBase(base: number): void {
  if (!Number.isFinite(base) || base <= 1) {
    throw new PositionalError("invalid-base", `The frequency base must be a finite number above 1, not ${base}.`);
  }
}

/** A sequence length between 1 and MAX_SEQUENCE_LENGTH. */
export function assertSequenceLength(length: number): void {
  if (!Number.isInteger(length) || length < 1) {
    throw new PositionalError("invalid-position", `The sequence length must be a whole number of at least 1, not ${length}.`);
  }
  if (length > MAX_SEQUENCE_LENGTH) {
    throw new PositionalError("too-long", `Use at most ${MAX_SEQUENCE_LENGTH} positions, not ${length}.`);
  }
}

/** A non-empty vector of finite numbers. */
export function assertFiniteVector(v: Vector, name = "The vector"): void {
  if (v.length === 0) throw new PositionalError("empty-vector", `${name} has no components.`);
  if (!v.every(Number.isFinite)) throw new PositionalError("non-finite", `${name} contains a value that is not a finite number.`);
}

export function assertSameLength(a: Vector, b: Vector): void {
  if (a.length !== b.length) {
    throw new PositionalError("length-mismatch", `The vectors have different dimensions (${a.length} and ${b.length}).`);
  }
}
