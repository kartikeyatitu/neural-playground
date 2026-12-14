/**
 * Execution layer for the Embeddings Implementation Lab, lesson 1.
 *
 * - parseVectorText turns what a learner types into numbers, or a clear reason it cannot.
 * - runVectors runs the lesson's real functions (vectors.ts) on those numbers.
 * - REFERENCE_TESTS are concrete calls with hand-worked expected results; they run in the
 *   browser ("Run tests") and in Vitest.
 *
 * Nothing is evaluated from text: learners choose inputs, never code.
 */
import { analyseVectors, magnitude as magnitudeSteps, type Magnitude } from "../embeddings/similarity";
import { parseCellValue } from "../embeddings/table";
import { VectorError, createVector, dimension, dotProduct, magnitude, type Vector, type VectorProblem } from "./vectors";

/** Most components a learner may type, to keep the worked output readable. */
export const MAX_COMPONENTS = 8;

export type ParseResult =
  | { ok: true; vector: number[] }
  | { ok: false; reason: "empty" | "too-many" | "not-a-number"; detail: string };

/**
 * Accepts "1, 3", "[1, 3]", "1 3" or "−0.5, 2". Every piece must be a plain decimal number;
 * anything else ("abc", "1e3", "--1") is rejected with the offending piece named.
 */
export function parseVectorText(text: string): ParseResult {
  const pieces = text
    .trim()
    .replace(/^\[|\]$/g, "")
    .split(/[\s,]+/)
    .filter((piece) => piece !== "");
  if (pieces.length === 0) return { ok: false, reason: "empty", detail: "Type at least one number." };
  if (pieces.length > MAX_COMPONENTS) {
    return { ok: false, reason: "too-many", detail: `Use at most ${MAX_COMPONENTS} components.` };
  }
  const vector: number[] = [];
  for (const piece of pieces) {
    const value = parseCellValue(piece, Number.MAX_VALUE);
    if (value === null) return { ok: false, reason: "not-a-number", detail: `“${piece}” is not a number.` };
    vector.push(value);
  }
  return { ok: true, vector };
}

export interface VectorReport {
  a: Vector;
  b: Vector;
  dimensionA: number;
  dimensionB: number;
  magnitudeA: number;
  magnitudeB: number;
  /** The squares and their sum behind each magnitude, for showing the working. */
  workingA: Magnitude;
  workingB: Magnitude;
  /** null when the dimensions differ: there is no dot product to show. */
  dot: { terms: { a: number; b: number; product: number }[]; value: number; meaning: string } | null;
  /** Why the dot product could not be computed, if it could not. */
  dotProblem: VectorProblem | null;
}

/**
 * A number for showing working: up to 6 significant digits, so small squares such as
 * 0.05² = 0.0025 are shown exactly instead of being rounded away. Typographic minus.
 */
export function formatWorking(value: number): string {
  const text = String(Number(value.toPrecision(6)));
  return (text === "-0" ? "0" : text).replace("-", "−");
}

/** What a positive, zero or negative dot product tells you, without claiming anything about meaning. */
export function describeDotProduct(value: number): string {
  if (value > 0) return "Positive: the vectors point broadly the same way (the angle between them is under 90°).";
  if (value < 0) return "Negative: the vectors point broadly apart (the angle between them is over 90°).";
  return "Zero: the vectors are perpendicular, or one of them is the zero vector.";
}

/**
 * Runs lesson 1's functions on two typed vectors. Each vector must parse and be valid on
 * its own; the dot product additionally needs equal dimensions, and its absence is reported
 * rather than thrown so the other results still show.
 */
export function runVectors(aText: string, bText: string): { ok: true; report: VectorReport } | { ok: false; which: "A" | "B"; detail: string } {
  const parsedA = parseVectorText(aText);
  if (!parsedA.ok) return { ok: false, which: "A", detail: parsedA.detail };
  const parsedB = parseVectorText(bText);
  if (!parsedB.ok) return { ok: false, which: "B", detail: parsedB.detail };

  const a = createVector(parsedA.vector);
  const b = createVector(parsedB.vector);
  let dot: VectorReport["dot"] = null;
  let dotProblem: VectorProblem | null = null;
  try {
    const value = dotProduct(a, b);
    // The per-component products come from the shared analysis, not a second implementation.
    const analysis = analyseVectors(a, b);
    dot = { terms: analysis.ok ? analysis.dot.terms : [], value, meaning: describeDotProduct(value) };
  } catch (error) {
    if (!(error instanceof VectorError)) throw error;
    dotProblem = error.problem;
  }
  return {
    ok: true,
    report: {
      a,
      b,
      dimensionA: dimension(a),
      dimensionB: dimension(b),
      magnitudeA: magnitude(a),
      magnitudeB: magnitude(b),
      workingA: magnitudeSteps(a),
      workingB: magnitudeSteps(b),
      dot,
      dotProblem,
    },
  };
}

export type ReferenceExpected = { kind: "value"; value: number; display?: string } | { kind: "throws"; problem: VectorProblem };

export interface ReferenceTest {
  /** The call as the learner reads it. */
  call: string;
  expected: ReferenceExpected;
  /** Why the expected result is right. */
  why: string;
  run: () => number;
}

/** Lesson 1's test cases, with results worked out by hand in `why`. */
export const REFERENCE_TESTS: readonly ReferenceTest[] = [
  { call: "dimension(createVector([1, 3]))", expected: { kind: "value", value: 2 }, why: "A has two components.", run: () => dimension(createVector([1, 3])) },
  { call: "dimension(createVector([3, 1]))", expected: { kind: "value", value: 2 }, why: "B has two components.", run: () => dimension(createVector([3, 1])) },
  {
    call: "dimension(createVector([0.1, -0.3, 0.2, 0.05]))",
    expected: { kind: "value", value: 4 },
    why: "Four components: the size of the embedding rows in the Learn lesson's example table.",
    run: () => dimension(createVector([0.1, -0.3, 0.2, 0.05])),
  },
  { call: "dotProduct([1, 3], [3, 1])", expected: { kind: "value", value: 6 }, why: "1×3 + 3×1 = 3 + 3 = 6.", run: () => dotProduct([1, 3], [3, 1]) },
  {
    call: "magnitude([1, 3])",
    expected: { kind: "value", value: Math.sqrt(10), display: "√10 ≈ 3.1623" },
    why: "√(1² + 3²) = √(1 + 9) = √10.",
    run: () => magnitude([1, 3]),
  },
  {
    call: "magnitude([3, 1])",
    expected: { kind: "value", value: Math.sqrt(10), display: "√10 ≈ 3.1623" },
    why: "√(3² + 1²) = √10: same length as A, pointing a different way.",
    run: () => magnitude([3, 1]),
  },
  { call: "magnitude([3, 4])", expected: { kind: "value", value: 5 }, why: "√(9 + 16) = √25 = 5.", run: () => magnitude([3, 4]) },
  { call: "dotProduct([1, 0], [0, 1])", expected: { kind: "value", value: 0 }, why: "1×0 + 0×1 = 0: perpendicular.", run: () => dotProduct([1, 0], [0, 1]) },
  {
    call: "dotProduct([1, 2], [1])",
    expected: { kind: "throws", problem: "dimension-mismatch" },
    why: "A 2D and a 1D vector have no matching components for the second position.",
    run: () => dotProduct([1, 2], [1]),
  },
  { call: "createVector([])", expected: { kind: "throws", problem: "empty" }, why: "A vector needs at least one component.", run: () => dimension(createVector([])) },
  {
    call: "createVector([1, NaN])",
    expected: { kind: "throws", problem: "non-finite" },
    why: "NaN is not a number you can compute with.",
    run: () => dimension(createVector([1, Number.NaN])),
  },
];

export const REFERENCE_TOLERANCE = 1e-12;

export interface ReferenceOutcome {
  pass: boolean;
  /** What the call actually returned or threw, for display. */
  actual: string;
}

export function runReferenceTest(test: ReferenceTest): ReferenceOutcome {
  try {
    const value = test.run();
    const pass = test.expected.kind === "value" && Math.abs(value - test.expected.value) <= REFERENCE_TOLERANCE;
    return { pass, actual: String(value) };
  } catch (error) {
    if (error instanceof VectorError) {
      const pass = test.expected.kind === "throws" && test.expected.problem === error.problem;
      return { pass, actual: `VectorError (${error.problem})` };
    }
    return { pass: false, actual: `threw ${error instanceof Error ? error.name : "an error"}` };
  }
}

export function describeExpected(expected: ReferenceExpected): string {
  return expected.kind === "throws" ? `VectorError (${expected.problem})` : (expected.display ?? String(expected.value));
}
