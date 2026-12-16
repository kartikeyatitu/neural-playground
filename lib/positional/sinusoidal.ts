/**
 * Sinusoidal positional encoding, as defined in "Attention Is All You Need" (Vaswani et al., 2017, §3.5):
 *
 *   PE(pos, 2i)     = sin(pos / base^(2i / d))
 *   PE(pos, 2i + 1) = cos(pos / base^(2i / d))      with base = 10000
 *
 * Dimensions 2i and 2i + 1 form pair i and share one angular frequency ωᵢ = base^(−2i / d).
 * An odd d is accepted: its last dimension is a sine whose cosine partner would fall outside
 * the vector. The values are fixed by the formula; nothing here is learned.
 */
import type { Matrix, Vector } from "../embeddings/vector-math";
import { PositionalError } from "./errors";
import {
  DEFAULT_BASE,
  assertBase,
  assertDimension,
  assertFiniteVector,
  assertPosition,
  assertSequenceLength,
} from "./validate";

/** Number of sine/cosine pairs in a d-dimensional encoding (the last may lack its cosine). */
export function pairCount(d: number): number {
  assertDimension(d);
  return Math.ceil(d / 2);
}

// #region angular-frequency
/** ωᵢ = base^(−2i/d), in radians per position, for pair i = 0 … ⌈d/2⌉ − 1. */
export function angularFrequency(pair: number, d: number, base = DEFAULT_BASE): number {
  assertBase(base);
  const pairs = pairCount(d);
  if (!Number.isInteger(pair) || pair < 0 || pair >= pairs) {
    throw new PositionalError("invalid-dimension", `Pair index must be a whole number from 0 to ${pairs - 1}, not ${pair}.`);
  }
  return base ** ((-2 * pair) / d);
}
// #endregion

/** Positions per full cycle of pair i: λᵢ = 2π / ωᵢ = 2π · base^(2i/d). */
export function wavelength(pair: number, d: number, base = DEFAULT_BASE): number {
  return (2 * Math.PI) / angularFrequency(pair, d, base);
}

// #region dimension-role
/** Which pair a dimension belongs to, and whether it is the sine or the cosine of that pair. */
export function dimensionRole(dimension: number, d: number): { pair: number; fn: "sin" | "cos" } {
  assertDimension(d);
  if (!Number.isInteger(dimension) || dimension < 0 || dimension >= d) {
    throw new PositionalError("invalid-dimension", `Dimension must be a whole number from 0 to ${d - 1}, not ${dimension}.`);
  }
  return { pair: Math.floor(dimension / 2), fn: dimension % 2 === 0 ? "sin" : "cos" };
}
// #endregion

// #region sinusoidal-value
/** One value: PE(pos, dimension). */
export function sinusoidalValue(position: number, dimension: number, d: number, base = DEFAULT_BASE): number {
  assertPosition(position);
  const { pair, fn } = dimensionRole(dimension, d);
  const angle = position * angularFrequency(pair, d, base);
  return fn === "sin" ? Math.sin(angle) : Math.cos(angle);
}
// #endregion

// #region sinusoidal-encoding
/** The d-dimensional encoding vector of one position. */
export function createSinusoidalEncoding(position: number, d: number, base = DEFAULT_BASE): number[] {
  assertPosition(position);
  assertDimension(d);
  assertBase(base);
  return Array.from({ length: d }, (_, dimension) => sinusoidalValue(position, dimension, d, base));
}
// #endregion

// #region encoding-matrix
/** The table for positions 0 … length − 1: one row per position, one column per dimension. */
export function createPositionalEncodingMatrix(length: number, d: number, base = DEFAULT_BASE): number[][] {
  assertSequenceLength(length);
  return Array.from({ length }, (_, position) => createSinusoidalEncoding(position, d, base));
}
// #endregion

// #region get-position-vector
/** Row `position` of an encoding table, refusing positions the table does not cover. */
export function getPositionVector(table: Matrix, position: number): Vector {
  assertPosition(position);
  const row = table[position];
  if (!row) {
    throw new PositionalError("too-long", `This table covers positions 0 to ${table.length - 1}; position ${position} is outside it.`);
  }
  return row;
}
// #endregion

/**
 * PE(pos + k) computed from PE(pos) alone, by rotating each (sin, cos) pair by k·ωᵢ:
 *   sin(a + b) = sin a·cos b + cos a·sin b,   cos(a + b) = cos a·cos b − sin a·sin b.
 * The same fixed linear map works for every pos, which is the property Vaswani et al. give
 * for choosing sinusoids. A trailing unpaired sine (odd d) cannot be shifted on its own.
 */
export function shiftEncoding(encoding: Vector, offset: number, base = DEFAULT_BASE): number[] {
  assertFiniteVector(encoding, "The encoding");
  if (!Number.isInteger(offset)) {
    throw new PositionalError("invalid-position", `The offset must be a whole number of positions, not ${offset}.`);
  }
  const d = encoding.length;
  if (d % 2 !== 0) throw new PositionalError("odd-dimension", "Shifting needs complete sine/cosine pairs, so d must be even.");
  const shifted = [...encoding];
  for (let pair = 0; pair < d / 2; pair += 1) {
    const b = offset * angularFrequency(pair, d, base);
    const s = encoding[2 * pair] ?? 0;
    const c = encoding[2 * pair + 1] ?? 0;
    shifted[2 * pair] = s * Math.cos(b) + c * Math.sin(b);
    shifted[2 * pair + 1] = c * Math.cos(b) - s * Math.sin(b);
  }
  return shifted;
}

export interface SinusoidalValueWorking {
  position: number;
  dimension: number;
  pair: number;
  fn: "sin" | "cos";
  /** 2i / d, the exponent of the base. */
  exponent: number;
  /** base^(2i/d): the position is divided by this. */
  divisor: number;
  /** pos / divisor = pos · ωᵢ, the angle in radians. */
  angle: number;
  value: number;
  frequency: number;
  wavelength: number;
}

/** Every intermediate number behind PE(pos, dimension), for showing the working. */
export function describeSinusoidalValue(position: number, dimension: number, d: number, base = DEFAULT_BASE): SinusoidalValueWorking {
  assertPosition(position);
  const { pair, fn } = dimensionRole(dimension, d);
  const frequency = angularFrequency(pair, d, base);
  const angle = position * frequency;
  return {
    position,
    dimension,
    pair,
    fn,
    exponent: (2 * pair) / d,
    divisor: 1 / frequency,
    angle,
    value: fn === "sin" ? Math.sin(angle) : Math.cos(angle),
    frequency,
    wavelength: (2 * Math.PI) / frequency,
  };
}
