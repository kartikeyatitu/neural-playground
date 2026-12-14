/**
 * Exercise for lesson 1: assemble a dot-product function line by line, then test it.
 *
 * Learners do not type free-form code (nothing is ever evaluated from text). Instead they
 * choose one line for each step. Every choice maps to real compiled behaviour below, so the
 * assembled function genuinely runs against the test cases, and wrong choices fail for the
 * real reason. `assembledSource` renders the same choices as the TypeScript the learner
 * sees; tests check that the shown code and the executed behaviour always correspond.
 */

export type GuardChoice = "check-lengths" | "no-check";
export type InitChoice = "zero" | "one";
export type AccumulateChoice = "multiply-add" | "add-add" | "overwrite";
export type ReturnChoice = "sum" | "square-root";

export interface DotProductChoices {
  guard: GuardChoice;
  init: InitChoice;
  accumulate: AccumulateChoice;
  result: ReturnChoice;
}

export type StepId = keyof DotProductChoices;

export interface StepOption<T extends string> {
  id: T;
  /** The line of TypeScript this choice contributes. */
  code: string;
}

export interface ExerciseStep<K extends StepId = StepId> {
  id: K;
  title: string;
  question: string;
  options: readonly StepOption<DotProductChoices[K]>[];
}

/** The four steps, in the order the lines appear in the function. Options are deliberately not in "correct first" order. */
export const EXERCISE_STEPS: readonly [
  ExerciseStep<"guard">,
  ExerciseStep<"init">,
  ExerciseStep<"accumulate">,
  ExerciseStep<"result">,
] = [
  {
    id: "guard",
    title: "Check the input",
    question: "What should happen before the loop?",
    options: [
      { id: "no-check", code: "// no check: start multiplying straight away" },
      { id: "check-lengths", code: 'if (a.length !== b.length) throw new RangeError("dimension mismatch");' },
    ],
  },
  {
    id: "init",
    title: "Start the running total",
    question: "What should the total start at?",
    options: [
      { id: "one", code: "let sum = 1;" },
      { id: "zero", code: "let sum = 0;" },
    ],
  },
  {
    id: "accumulate",
    title: "Combine one pair of components",
    question: "What happens to each matching pair a[i], b[i]?",
    options: [
      { id: "add-add", code: "sum += a[i] + b[i];" },
      { id: "overwrite", code: "sum = a[i] * b[i];" },
      { id: "multiply-add", code: "sum += a[i] * b[i];" },
    ],
  },
  {
    id: "result",
    title: "Return the answer",
    question: "What should the function return?",
    options: [
      { id: "square-root", code: "return Math.sqrt(sum);" },
      { id: "sum", code: "return sum;" },
    ],
  },
];

export const CORRECT_CHOICES: DotProductChoices = {
  guard: "check-lengths",
  init: "zero",
  accumulate: "multiply-add",
  result: "sum",
};

const optionCode = <K extends StepId>(step: K, id: DotProductChoices[K]): string => {
  const found = EXERCISE_STEPS.find((candidate) => candidate.id === step) as ExerciseStep<K> | undefined;
  return found?.options.find((option) => option.id === id)?.code ?? "";
};

/** The function the learner assembled, as TypeScript, exactly as shown on the page. */
export function assembledSource(choices: DotProductChoices): string {
  return [
    "function dotProduct(a: number[], b: number[]): number {",
    `  ${optionCode("guard", choices.guard)}`,
    `  ${optionCode("init", choices.init)}`,
    "  for (let i = 0; i < a.length; i++) {",
    `    ${optionCode("accumulate", choices.accumulate)}`,
    "  }",
    `  ${optionCode("result", choices.result)}`,
    "}",
  ].join("\n");
}

/** Like assembledSource, with a placeholder comment for every step not chosen yet. */
export function previewSource(choices: Partial<DotProductChoices>): string {
  const line = <K extends StepId>(step: K, number: number) => {
    const chosen = choices[step];
    return chosen === undefined ? `/* step ${number}: choose a line */` : optionCode(step, chosen);
  };
  return [
    "function dotProduct(a: number[], b: number[]): number {",
    `  ${line("guard", 1)}`,
    `  ${line("init", 2)}`,
    "  for (let i = 0; i < a.length; i++) {",
    `    ${line("accumulate", 3)}`,
    "  }",
    `  ${line("result", 4)}`,
    "}",
  ].join("\n");
}

/**
 * The executable version of the same choices. Like the TypeScript it mirrors, the loop runs
 * over a.length; a missing b[i] behaves as JavaScript's `undefined` does in arithmetic (NaN).
 */
export function assembleDotProduct(choices: DotProductChoices): (a: readonly number[], b: readonly number[]) => number {
  return (a, b) => {
    if (choices.guard === "check-lengths" && a.length !== b.length) throw new RangeError("dimension mismatch");
    let sum = choices.init === "zero" ? 0 : 1;
    for (let i = 0; i < a.length; i++) {
      const ai = a[i] ?? Number.NaN;
      const bi = b[i] ?? Number.NaN;
      if (choices.accumulate === "multiply-add") sum += ai * bi;
      else if (choices.accumulate === "add-add") sum += ai + bi;
      else sum = ai * bi;
    }
    return choices.result === "sum" ? sum : Math.sqrt(sum);
  };
}

export type Expected = { kind: "value"; value: number } | { kind: "throws" };

export interface ExerciseTest {
  call: string;
  a: readonly number[];
  b: readonly number[];
  expected: Expected;
  /** Why this is the right answer: shown when the test passes. */
  why: string;
}

export const EXERCISE_TESTS: readonly ExerciseTest[] = [
  { call: "dotProduct([1, 3], [3, 1])", a: [1, 3], b: [3, 1], expected: { kind: "value", value: 6 }, why: "1×3 + 3×1 = 3 + 3 = 6." },
  { call: "dotProduct([1, 0], [0, 1])", a: [1, 0], b: [0, 1], expected: { kind: "value", value: 0 }, why: "1×0 + 0×1 = 0: perpendicular vectors." },
  {
    call: "dotProduct([2, -1, 4], [0.5, 3, -1])",
    a: [2, -1, 4],
    b: [0.5, 3, -1],
    expected: { kind: "value", value: -6 },
    why: "2×0.5 + (−1)×3 + 4×(−1) = 1 − 3 − 4 = −6: works in 3D and with negatives.",
  },
  {
    call: "dotProduct([1, 2], [1])",
    a: [1, 2],
    b: [1],
    expected: { kind: "throws" },
    why: "Vectors of different dimensions have no dot product, so the function must refuse them.",
  },
  {
    call: "dotProduct([3], [3, 4])",
    a: [3],
    b: [3, 4],
    expected: { kind: "throws" },
    why: "Also a mismatch, but this time the longer vector is second.",
  },
];

/** Tolerance for comparing numbers, so 0.1 + 0.2 style rounding never fails a correct answer. */
export const TOLERANCE = 1e-9;

export type Actual = { kind: "value"; value: number } | { kind: "threw"; message: string };

export interface TestResult {
  test: ExerciseTest;
  actual: Actual;
  pass: boolean;
  /** Why it passed, or what in the learner's choices made it fail. */
  explanation: string;
}

export function formatActual(actual: Actual): string {
  if (actual.kind === "threw") return `an error (“${actual.message}”)`;
  if (Number.isNaN(actual.value)) return "NaN";
  return String(Math.round(actual.value * 1e6) / 1e6);
}

export function formatExpected(expected: Expected): string {
  return expected.kind === "throws" ? "an error" : String(expected.value);
}

/** Explains a failure from the choices that caused it, most fundamental first. */
function explainFailure(choices: DotProductChoices, test: ExerciseTest, actual: Actual): string {
  if (test.expected.kind === "throws") {
    const silent = actual.kind === "value" && !Number.isNaN(actual.value);
    return silent
      ? `Without a length check the loop only reads the first ${test.a.length} component${test.a.length === 1 ? "" : "s"}, so it silently returns ${formatActual(actual)}: a wrong answer with no warning.`
      : `Without a length check the loop reads b[${test.b.length}], which does not exist (undefined), so the arithmetic gives NaN instead of a clear error.`;
  }
  const reasons: string[] = [];
  if (choices.accumulate === "add-add") reasons.push("each pair is added (a[i] + b[i]) instead of multiplied");
  if (choices.accumulate === "overwrite") reasons.push("`sum = …` replaces the total each time, so only the last pair counts");
  if (choices.init === "one") reasons.push("the total starts at 1, which adds an extra 1 to every answer");
  if (choices.result === "square-root") reasons.push("returning √sum gives a length-like number; the dot product is the sum itself");
  if (reasons.length === 0) return "The calculation looks right; check the length test above.";
  return `Got ${formatActual(actual)} instead of ${formatExpected(test.expected)}: ${reasons.join("; ")}.`;
}

function matches(expected: Expected, actual: Actual): boolean {
  if (expected.kind === "throws") return actual.kind === "threw";
  return actual.kind === "value" && Math.abs(actual.value - expected.value) <= TOLERANCE;
}

/** Runs the assembled function against every exercise test. */
export function gradeExercise(choices: DotProductChoices): { results: TestResult[]; passed: number; total: number } {
  const run = assembleDotProduct(choices);
  const results = EXERCISE_TESTS.map((test): TestResult => {
    let actual: Actual;
    try {
      actual = { kind: "value", value: run(test.a, test.b) };
    } catch (error) {
      actual = { kind: "threw", message: error instanceof Error ? error.message : String(error) };
    }
    const pass = matches(test.expected, actual);
    return { test, actual, pass, explanation: pass ? test.why : explainFailure(choices, test, actual) };
  });
  return { results, passed: results.filter((result) => result.pass).length, total: results.length };
}

/** Steps still without a choice, for a helpful message instead of a disabled button. */
export function missingSteps(choices: Partial<DotProductChoices>): StepId[] {
  return EXERCISE_STEPS.filter((step) => choices[step.id] === undefined).map((step) => step.id);
}

export function isComplete(choices: Partial<DotProductChoices>): choices is DotProductChoices {
  return missingSteps(choices).length === 0;
}
