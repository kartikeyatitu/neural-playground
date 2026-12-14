/**
 * Step-by-step vector comparison for the Similarity explorer.
 *
 * analyseVectors never throws and never returns NaN: invalid input comes back as a typed
 * reason, and a zero vector gives an explicitly undefined cosine. The arithmetic reuses
 * vector-math.ts; this module adds validation, the visible intermediate steps, and
 * snapping of floating-point results that are within ANGLE_TOLERANCE of 0°, 90° or 180°.
 */
import { angleDegrees, dot, norm, type Vector } from "./vector-math";

/** Cosines this close to −1, 0 or 1 are treated as exactly that value. */
export const ANGLE_TOLERANCE = 1e-9;

export type VectorProblem = "empty" | "dimension-mismatch" | "non-finite";

export interface DotTerm {
  a: number;
  b: number;
  product: number;
}

export interface Magnitude {
  squares: number[];
  sumOfSquares: number;
  /** ‖v‖ = √(sum of squares) */
  value: number;
}

/** Purely geometric description of the angle; never a claim about meaning. */
export type Relation = "same-direction" | "acute" | "perpendicular" | "obtuse" | "opposite";

export type CosineResult =
  | { defined: true; value: number; degrees: number; relation: Relation }
  | { defined: false; reason: "zero-vector"; zeroVectors: ("a" | "b")[] };

export type VectorAnalysis =
  | { ok: false; reason: VectorProblem }
  | {
      ok: true;
      dot: { terms: DotTerm[]; sum: number };
      magnitudeA: Magnitude;
      magnitudeB: Magnitude;
      cosine: CosineResult;
    };

export function validatePair(a: Vector, b: Vector): VectorProblem | null {
  if (a.length === 0 || b.length === 0) return "empty";
  if (a.length !== b.length) return "dimension-mismatch";
  if (![...a, ...b].every(Number.isFinite)) return "non-finite";
  return null;
}

export function magnitude(v: Vector): Magnitude {
  const squares = v.map((x) => x * x);
  return { squares, sumOfSquares: squares.reduce((sum, x) => sum + x, 0), value: norm(v) };
}

function relationFor(cos: number): Relation {
  if (cos === 1) return "same-direction";
  if (cos === -1) return "opposite";
  if (cos === 0) return "perpendicular";
  return cos > 0 ? "acute" : "obtuse";
}

/** Snap floating-point noise: 0.9999999999999999 → 1, 1e-17 → 0. */
function snap(cos: number): number {
  const clamped = Math.min(1, Math.max(-1, cos));
  for (const exact of [1, -1, 0]) {
    if (Math.abs(clamped - exact) < ANGLE_TOLERANCE) return exact;
  }
  return clamped;
}

const EXACT_DEGREES: Record<string, number> = { "1": 0, "0": 90, "-1": 180 };

export function analyseVectors(a: Vector, b: Vector): VectorAnalysis {
  const problem = validatePair(a, b);
  if (problem) return { ok: false, reason: problem };

  const terms = a.map((x, i) => {
    const y = b[i] ?? 0;
    return { a: x, b: y, product: x * y };
  });
  const sum = dot(a, b);
  const magnitudeA = magnitude(a);
  const magnitudeB = magnitude(b);

  const zeroVectors = (["a", "b"] as const).filter((name) => (name === "a" ? magnitudeA : magnitudeB).value === 0);
  if (zeroVectors.length > 0) {
    return { ok: true, dot: { terms, sum }, magnitudeA, magnitudeB, cosine: { defined: false, reason: "zero-vector", zeroVectors } };
  }

  const value = snap(sum / (magnitudeA.value * magnitudeB.value));
  const degrees = EXACT_DEGREES[String(value)] ?? angleDegrees(a, b);
  return {
    ok: true,
    dot: { terms, sum },
    magnitudeA,
    magnitudeB,
    cosine: { defined: true, value, degrees, relation: relationFor(value) },
  };
}

/** The point on the line through b closest to a: ((a · b) / ‖b‖²) b. Null when b is zero or input is invalid. */
export function projectOnto(a: Vector, b: Vector): number[] | null {
  if (validatePair(a, b)) return null;
  const lengthSquared = dot(b, b);
  if (lengthSquared === 0) return null;
  const factor = dot(a, b) / lengthSquared;
  return b.map((x) => x * factor);
}

/** Signed length of a's shadow on b: (a · b) / ‖b‖. Null when b is zero or input is invalid. */
export function scalarProjection(a: Vector, b: Vector): number | null {
  if (validatePair(a, b)) return null;
  const length = norm(b);
  return length === 0 ? null : dot(a, b) / length;
}

/** Smallest non-zero coordinate the lab will show; below it a value would display as 0.00. */
export const MIN_VISIBLE = 0.01;

/**
 * Whether scaling v by `factor` keeps every coordinate within ±limit and every non-zero
 * coordinate at least MIN_VISIBLE in size, so the result can be drawn and read.
 */
export function canScale(v: Vector, factor: number, limit: number): boolean {
  if (!Number.isFinite(factor) || factor === 0) return false;
  return v.every((x) => {
    const scaled = Math.abs(x * factor);
    return scaled <= limit && (x === 0 || scaled >= MIN_VISIBLE);
  });
}

/** Up to 3 decimals, trailing zeros dropped, typographic minus: 3 → "3", −0.5 → "−0.5". */
export function formatCompact(value: number): string {
  const rounded = Math.round(value * 1000) / 1000;
  const text = String(rounded === 0 ? 0 : rounded);
  return text.replace("-", "−");
}

/** A number as a term in a sum or product: negatives are bracketed, "(−1)". */
export function formatTerm(value: number): string {
  const text = formatCompact(value);
  return value < 0 && text !== "0" ? `(${text})` : text;
}
