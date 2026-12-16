/**
 * Generic test running shared by the Implement courses (Embeddings, Positional Encoding): deep
 * comparison with a tolerance, display of any value, runners for learner input, and "find the
 * correct implementation" exercises. Every function a test, runner or exercise calls is
 * compiled TypeScript; nothing is evaluated from text.
 */

export const COURSE_TOLERANCE = 1e-9;

/** Numbers within tolerance; arrays and plain objects compared element by element. */
export function sameValue(actual: unknown, expected: unknown, tolerance = COURSE_TOLERANCE): boolean {
  if (typeof actual === "number" && typeof expected === "number") {
    if (Number.isNaN(actual) || Number.isNaN(expected)) return false;
    return Math.abs(actual - expected) <= tolerance;
  }
  if (Array.isArray(actual) && Array.isArray(expected)) {
    return actual.length === expected.length && actual.every((value, i) => sameValue(value, expected[i], tolerance));
  }
  if (actual && expected && typeof actual === "object" && typeof expected === "object") {
    const keys = Object.keys(expected);
    return keys.length === Object.keys(actual).length && keys.every((k) => sameValue((actual as Record<string, unknown>)[k], (expected as Record<string, unknown>)[k], tolerance));
  }
  return actual === expected;
}

/** Compact display: numbers to 4 decimals with a typographic minus, arrays in brackets. */
export function formatValue(value: unknown): string {
  if (typeof value === "number") {
    if (Number.isNaN(value)) return "NaN";
    const text = String(Math.round(value * 10_000) / 10_000);
    return (text === "-0" ? "0" : text).replace("-", "−");
  }
  if (typeof value === "string") return `"${value}"`;
  if (Array.isArray(value)) return `[${value.map(formatValue).join(", ")}]`;
  if (value === undefined) return "undefined";
  if (value === null) return "null";
  return JSON.stringify(value);
}

export type CourseExpected = { kind: "value"; value: unknown; display?: string } | { kind: "throws"; problem?: string };

export interface CourseTest {
  /** The call as the learner reads it. */
  call: string;
  expected: CourseExpected;
  /** Why the expected result is right. */
  why: string;
  run: () => unknown;
}

export interface CourseOutcome {
  pass: boolean;
  actual: string;
}

const problemOf = (error: unknown): string | undefined =>
  error && typeof error === "object" && "problem" in error && typeof error.problem === "string" ? error.problem : undefined;

export function describeCourseExpected(expected: CourseExpected): string {
  if (expected.kind === "throws") return expected.problem ? `an error (${expected.problem})` : "an error";
  return expected.display ?? formatValue(expected.value);
}

export function runCourseTest(test: CourseTest): CourseOutcome {
  try {
    const value = test.run();
    return { pass: test.expected.kind === "value" && sameValue(value, test.expected.value), actual: formatValue(value) };
  } catch (error) {
    const problem = problemOf(error);
    const pass = test.expected.kind === "throws" && (test.expected.problem === undefined || test.expected.problem === problem);
    return { pass, actual: `an error (${problem ?? (error instanceof Error ? error.message : "unknown")})` };
  }
}

// ── Runners: a lesson's code on the learner's input ─────────────────────────

export type RunnerOutput = { ok: true; rows: { label: string; value: string }[] } | { ok: false; message: string };

export interface RunnerSpec {
  intro: string;
  inputs: readonly { label: string; defaultValue: string }[];
  samples: readonly { label: string; values: readonly string[] }[];
  /** Parses the typed text itself and runs compiled functions; never evaluates the text. */
  run: (values: readonly string[]) => RunnerOutput;
}

// ── "Find the correct implementation" exercises ─────────────────────────────

export interface ExerciseCase {
  call: string;
  /** Arguments passed to each candidate. */
  args: readonly unknown[];
  expected: CourseExpected;
  why: string;
}

export interface Candidate {
  id: string;
  /** Name of the snippet showing this candidate's real source. */
  snippet: string;
  /** Runs the candidate's compiled function with a case's arguments. */
  run: (args: readonly unknown[]) => unknown;
  /** null for the correct implementation; otherwise what is wrong, shown on failures. */
  bug: string | null;
}

export interface CandidateExercise {
  prompt: string;
  cases: readonly ExerciseCase[];
  candidates: readonly Candidate[];
}

export interface CaseResult {
  case: ExerciseCase;
  pass: boolean;
  actual: string;
  explanation: string;
}

/** Runs one candidate against every case; failures explain the candidate's bug. */
export function gradeCandidate(exercise: CandidateExercise, candidateId: string): { results: CaseResult[]; passed: number; total: number } | null {
  const candidate = exercise.candidates.find((c) => c.id === candidateId);
  if (!candidate) return null;
  const results = exercise.cases.map((testCase): CaseResult => {
    const outcome = runCourseTest({ call: testCase.call, expected: testCase.expected, why: testCase.why, run: () => candidate.run(testCase.args) });
    const explanation = outcome.pass
      ? testCase.why
      : `Expected ${describeCourseExpected(testCase.expected)}, got ${outcome.actual}. ${candidate.bug ?? "This version should pass; please report this."}`;
    return { case: testCase, pass: outcome.pass, actual: outcome.actual, explanation };
  });
  return { results, passed: results.filter((r) => r.pass).length, total: results.length };
}
