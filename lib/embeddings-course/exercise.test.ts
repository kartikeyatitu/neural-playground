import { describe, expect, it } from "vitest";
import {
  CORRECT_CHOICES,
  EXERCISE_STEPS,
  EXERCISE_TESTS,
  assembleDotProduct,
  assembledSource,
  formatActual,
  gradeExercise,
  isComplete,
  missingSteps,
  previewSource,
  type DotProductChoices,
} from "./exercise";
import { dotProduct } from "./vectors";

/** Every combination of choices: 2 × 2 × 3 × 2 = 24 programs. */
function allChoices(): DotProductChoices[] {
  const [guard, init, accumulate, result] = EXERCISE_STEPS;
  return guard.options.flatMap((g) =>
    init.options.flatMap((i) =>
      accumulate.options.flatMap((acc) =>
        result.options.map((r) => ({ guard: g.id, init: i.id, accumulate: acc.id, result: r.id })),
      ),
    ),
  );
}

describe("the correct assembly", () => {
  it("passes every exercise test", () => {
    const { passed, total, results } = gradeExercise(CORRECT_CHOICES);
    expect(total).toBe(5);
    expect(passed).toBe(5);
    expect(results.every((result) => result.explanation === result.test.why)).toBe(true);
  });

  it("agrees with the lesson's reference dotProduct on every valid test", () => {
    const assembled = assembleDotProduct(CORRECT_CHOICES);
    for (const test of EXERCISE_TESTS.filter((t) => t.expected.kind === "value")) {
      expect(assembled(test.a, test.b)).toBe(dotProduct(test.a, test.b));
    }
  });

  it("is shown as exactly this TypeScript", () => {
    expect(assembledSource(CORRECT_CHOICES)).toBe(
      [
        "function dotProduct(a: number[], b: number[]): number {",
        '  if (a.length !== b.length) throw new RangeError("dimension mismatch");',
        "  let sum = 0;",
        "  for (let i = 0; i < a.length; i++) {",
        "    sum += a[i] * b[i];",
        "  }",
        "  return sum;",
        "}",
      ].join("\n"),
    );
  });
});

describe("wrong choices fail for the real reason", () => {
  const withChoice = (change: Partial<DotProductChoices>) => ({ ...CORRECT_CHOICES, ...change });
  const first = (choices: DotProductChoices) => gradeExercise(choices).results[0];

  it("adding instead of multiplying gives (1+3) + (3+1) = 8", () => {
    const result = first(withChoice({ accumulate: "add-add" }));
    expect(result?.actual).toEqual({ kind: "value", value: 8 });
    expect(result?.pass).toBe(false);
    expect(result?.explanation).toMatch(/added .* instead of multiplied/);
  });

  it("starting at 1 gives 1 + 3 + 3 = 7", () => {
    expect(first(withChoice({ init: "one" }))?.actual).toEqual({ kind: "value", value: 7 });
  });

  it("overwriting keeps only the last pair: 3 × 1 = 3", () => {
    expect(first(withChoice({ accumulate: "overwrite" }))?.actual).toEqual({ kind: "value", value: 3 });
  });

  it("returning the square root gives √6", () => {
    const actual = first(withChoice({ result: "square-root" }))?.actual;
    expect(actual?.kind === "value" && actual.value).toBeCloseTo(Math.sqrt(6), 12);
  });

  it("without a length check, a short second vector gives NaN and a short first vector a silent wrong answer", () => {
    const { results } = gradeExercise(withChoice({ guard: "no-check" }));
    const [, , , shortB, shortA] = results;
    // [1,2]·[1]: 1×1 + 2×undefined = NaN
    expect(shortB?.actual.kind === "value" && Number.isNaN(shortB.actual.value)).toBe(true);
    expect(shortB?.explanation).toMatch(/NaN/);
    // [3]·[3,4]: the loop stops after a's one component, giving 9 with no warning
    expect(shortA?.actual).toEqual({ kind: "value", value: 9 });
    expect(shortA?.explanation).toMatch(/silently returns 9/);
    // The three same-length tests still pass: a missing check is invisible until the input is wrong.
    expect(results.slice(0, 3).every((result) => result.pass)).toBe(true);
  });

  it("only the correct assembly passes all tests; every other one of the 24 fails at least one", () => {
    const programs = allChoices();
    expect(programs).toHaveLength(24);
    const perfect = programs.filter((choices) => gradeExercise(choices).passed === EXERCISE_TESTS.length);
    expect(perfect).toEqual([CORRECT_CHOICES]);
  });
});

describe("shown code matches executed behaviour", () => {
  it("includes the chosen line for every step, for every combination", () => {
    for (const choices of allChoices()) {
      const source = assembledSource(choices);
      for (const step of EXERCISE_STEPS) {
        const option = step.options.find((candidate) => candidate.id === choices[step.id]);
        expect(source).toContain(option?.code);
      }
    }
  });

  it("offers distinct options, and never lists the correct one first in every step", () => {
    for (const step of EXERCISE_STEPS) {
      const ids = step.options.map((option) => option.id);
      expect(ids.filter((id, index) => ids.indexOf(id) !== index)).toEqual([]);
      expect(ids).toContain(CORRECT_CHOICES[step.id]);
    }
    expect(EXERCISE_STEPS.every((step) => step.options[0]?.id === CORRECT_CHOICES[step.id])).toBe(false);
  });
});

describe("incomplete choices", () => {
  it("lists the steps still missing", () => {
    expect(missingSteps({})).toEqual(["guard", "init", "accumulate", "result"]);
    expect(missingSteps({ guard: "no-check", result: "sum" })).toEqual(["init", "accumulate"]);
    expect(isComplete({ ...CORRECT_CHOICES })).toBe(true);
    expect(isComplete({ guard: "no-check" })).toBe(false);
  });
});

describe("previewSource", () => {
  it("shows placeholders for steps not chosen, and the full source once all are", () => {
    const partial = previewSource({ init: "zero" });
    expect(partial).toContain("/* step 1: choose a line */");
    expect(partial).toContain("let sum = 0;");
    expect(partial).toContain("/* step 4: choose a line */");
    expect(previewSource(CORRECT_CHOICES)).toBe(assembledSource(CORRECT_CHOICES));
  });
});

describe("formatActual", () => {
  it("formats values, NaN and errors", () => {
    expect(formatActual({ kind: "value", value: 6 })).toBe("6");
    expect(formatActual({ kind: "value", value: Math.sqrt(6) })).toBe("2.44949");
    expect(formatActual({ kind: "value", value: Number.NaN })).toBe("NaN");
    expect(formatActual({ kind: "threw", message: "dimension mismatch" })).toBe("an error (“dimension mismatch”)");
  });
});
