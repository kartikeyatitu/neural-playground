/**
 * Small, exact vector helpers for the Embeddings lesson's worked examples.
 * Lesson numbers are computed with these functions instead of typed by hand,
 * so the prose and the arithmetic can never disagree.
 */

export type Vector = readonly number[];
export type Matrix = readonly Vector[];

function assertSameLength(a: Vector, b: Vector): void {
  if (a.length !== b.length) {
    throw new RangeError(`Vectors have different lengths: ${a.length} and ${b.length}`);
  }
}

export function dot(a: Vector, b: Vector): number {
  assertSameLength(a, b);
  return a.reduce((sum, value, index) => sum + value * (b[index] ?? 0), 0);
}

/** Euclidean length ‖v‖. */
export function norm(v: Vector): number {
  return Math.sqrt(dot(v, v));
}

/** v / ‖v‖: the unit vector in v's direction. Throws for a zero vector, which has no direction. */
export function normalize(v: Vector): number[] {
  const length = norm(v);
  if (length === 0) throw new RangeError("A zero vector has no direction to normalise");
  return v.map((value) => value / length);
}

/** cos θ = a · b / (‖a‖ ‖b‖). Throws for a zero vector, whose angle is undefined. */
export function cosine(a: Vector, b: Vector): number {
  const lengths = norm(a) * norm(b);
  if (lengths === 0) throw new RangeError("Cosine similarity is undefined for a zero vector");
  return dot(a, b) / lengths;
}

/** Angle between two vectors, in degrees. */
export function angleDegrees(a: Vector, b: Vector): number {
  // Clamp: rounding can push cos θ a hair outside [-1, 1].
  const c = Math.min(1, Math.max(-1, cosine(a, b)));
  return (Math.acos(c) * 180) / Math.PI;
}

export function distance(a: Vector, b: Vector): number {
  return norm(subtract(a, b));
}

export function add(a: Vector, b: Vector): number[] {
  assertSameLength(a, b);
  return a.map((value, index) => value + (b[index] ?? 0));
}

export function subtract(a: Vector, b: Vector): number[] {
  assertSameLength(a, b);
  return a.map((value, index) => value - (b[index] ?? 0));
}

export function scale(v: Vector, factor: number): number[] {
  return v.map((value) => value * factor);
}

/** One-hot vector of the given size with a 1 at `index`. */
export function oneHot(index: number, size: number): number[] {
  if (!Number.isInteger(index) || index < 0 || index >= size) {
    throw new RangeError(`Index ${index} is outside 0…${size - 1}`);
  }
  return Array.from({ length: size }, (_, i) => (i === index ? 1 : 0));
}

/** Row vector × matrix: v (1 × rows) · M (rows × columns). */
export function vectorTimesMatrix(v: Vector, m: Matrix): number[] {
  if (v.length !== m.length) throw new RangeError("Vector length must equal the number of matrix rows");
  const columns = m[0]?.length ?? 0;
  return Array.from({ length: columns }, (_, column) =>
    m.reduce((sum, row, rowIndex) => sum + (v[rowIndex] ?? 0) * (row[column] ?? 0), 0),
  );
}

/** Embedding lookup: the rows of `table` selected by `ids`, in order. */
export function lookupRows(table: Matrix, ids: readonly number[]): Vector[] {
  return ids.map((id) => {
    const row = table[id];
    if (!row) throw new RangeError(`Token ID ${id} has no row in a table of ${table.length} rows`);
    return row;
  });
}

/** Numerically stable softmax. */
export function softmax(logits: Vector): number[] {
  const max = Math.max(...logits);
  const exps = logits.map((value) => Math.exp(value - max));
  const total = exps.reduce((sum, value) => sum + value, 0);
  return exps.map((value) => value / total);
}

/** Fixed decimals with a true minus sign; "-0.00" becomes "0.00". */
export function formatNumber(value: number, digits = 2): string {
  const text = value.toFixed(digits);
  const isZero = Number(text) === 0;
  return isZero ? (0).toFixed(digits) : text.replace("-", "−");
}

export function formatVector(v: Vector, digits = 2): string {
  return `[${v.map((value) => formatNumber(value, digits)).join(", ")}]`;
}
