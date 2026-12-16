import { describe, expect, it } from "vitest";
import { describeCourseExpected, formatValue, gradeCandidate, runCourseTest, sameValue } from "../course/course-tests";
import { EmbeddingError } from "./errors";
import { lookupSequence, oneHotLookup } from "./lookup";
import { createEmbeddingMatrix, getRow } from "./matrix";
import { COURSE_LESSON_IDS, COURSE_TESTS, EXERCISES, EXAMPLE_MATRIX, RUNNERS, type ExerciseLessonId } from "./registry";
import { updateRow } from "./train";

const EXERCISE_IDS = COURSE_LESSON_IDS.filter((id): id is ExerciseLessonId => id !== "vectors");

describe("reference tests", () => {
  it.each(COURSE_LESSON_IDS.map((id) => [id]))("all pass for %s", (id) => {
    const tests = COURSE_TESTS[id];
    expect(tests.length).toBeGreaterThanOrEqual(5);
    for (const test of tests) expect(runCourseTest(test), `${id}: ${test.call}`).toMatchObject({ pass: true });
  });
});

describe("exercises", () => {
  it.each(EXERCISE_IDS.map((id) => [id]))("%s: exactly one candidate passes every case; each other fails at least one and names its bug", (id) => {
    const exercise = EXERCISES[id];
    expect(exercise.candidates).toHaveLength(3);
    const perfect = exercise.candidates.filter((c) => {
      const grade = gradeCandidate(exercise, c.id);
      return grade !== null && grade.passed === grade.total;
    });
    expect(perfect.map((c) => c.bug)).toEqual([null]);
    for (const candidate of exercise.candidates.filter((c) => c.bug !== null)) {
      const grade = gradeCandidate(exercise, candidate.id);
      expect(grade?.passed, candidate.id).toBeLessThan(grade?.total ?? 0);
      const failure = grade?.results.find((r) => !r.pass);
      expect(failure?.explanation, candidate.id).toContain(candidate.bug ?? "");
      expect(failure?.explanation).toMatch(/^Expected .+, got /);
    }
  });

  it("does not always put the correct candidate first", () => {
    const firstCorrect = EXERCISE_IDS.filter((id) => EXERCISES[id].candidates[0]?.bug === null);
    expect(firstCorrect.length).toBeLessThan(EXERCISE_IDS.length);
  });

  it("returns null for an unknown candidate", () => {
    expect(gradeCandidate(EXERCISES.training, "nope")).toBeNull();
  });
});

describe("runners", () => {
  it.each(EXERCISE_IDS.map((id) => [id]))("%s runs on its default input and every sample without throwing", (id) => {
    const runner = RUNNERS[id];
    expect(runner.run(runner.inputs.map((i) => i.defaultValue))).toMatchObject({ ok: true });
    for (const sample of runner.samples) expect(() => runner.run(sample.values)).not.toThrow();
  });

  it("reports bad input as a message, not a crash", () => {
    expect(RUNNERS["embedding-matrix"].run(["x", "4"])).toMatchObject({ ok: false });
    expect(RUNNERS["embedding-lookup"].run(["the bird"])).toEqual({ ok: false, message: "“bird” is not in the vocabulary." });
    expect(RUNNERS.training.run(["0", "3"])).toMatchObject({ ok: false });
    expect(RUNNERS.positions.run(["the cat and the dog ran"])).toMatchObject({ ok: false });
  });

  it("shows the one-hot product equal to the looked-up row", () => {
    const result = RUNNERS["embedding-lookup"].run(["dog"]);
    expect(result.ok && result.rows.at(-1)?.value).toBe("[0.70, 0.20, −0.30, 0.40] (same as row 3)");
  });

  it("compares repeated tokens before and after positions in the pipeline", () => {
    const result = RUNNERS.pipeline.run(["the cat and the dog"]);
    expect(result.ok && result.rows.at(-1)).toEqual({ label: "5. positions 0 and 3", value: "cos before 1 · after 0.906" });
  });
});

describe("invariants", () => {
  it("one-hot lookup equals row lookup for every row of random tables", () => {
    for (const seed of [1, 2, 3]) {
      const m = createEmbeddingMatrix(["a", "b", "c", "d", "e"], 6, seed);
      m.values.forEach((_, id) => expect(sameValue(oneHotLookup(m, id), getRow(m, id), 1e-12)).toBe(true));
    }
  });

  it("lookup preserves order and length, and repeated IDs give identical rows", () => {
    const rows = lookupSequence(EXAMPLE_MATRIX, [3, 1, 3]);
    expect(rows).toHaveLength(3);
    expect(rows[0]).toBe(rows[2]);
  });

  it("updateRow changes exactly one row and never the input", () => {
    const before = JSON.stringify(EXAMPLE_MATRIX.values);
    const after = updateRow(EXAMPLE_MATRIX, 4, [1, 1, 1, 1], 0.5);
    expect(JSON.stringify(EXAMPLE_MATRIX.values)).toBe(before);
    expect(after.values.filter((r, i) => r !== EXAMPLE_MATRIX.values[i])).toHaveLength(1);
    expect(() => updateRow(EXAMPLE_MATRIX, 99, [1], 0.1)).toThrow(EmbeddingError);
  });
});

describe("course test engine", () => {
  it("compares numbers with a tolerance, and arrays and objects deeply", () => {
    expect(sameValue(0.1 + 0.2, 0.3)).toBe(true);
    expect(sameValue([1, [2, 3]], [1, [2, 3.0000000001]])).toBe(true);
    expect(sameValue({ a: 1, b: [2] }, { a: 1, b: [2] })).toBe(true);
    expect(sameValue({ a: 1 }, { a: 1, b: 2 })).toBe(false);
    expect(sameValue([1, 2], [1, 2, 3])).toBe(false);
    expect(sameValue(Number.NaN, Number.NaN)).toBe(false);
    expect(sameValue(undefined, [1])).toBe(false);
  });

  it("formats values for display", () => {
    expect(formatValue([0.123456, -2, "x"])).toBe('[0.1235, −2, "x"]');
    expect(formatValue(undefined)).toBe("undefined");
    expect(formatValue(Number.NaN)).toBe("NaN");
    expect(formatValue(-0.00001)).toBe("0");
  });

  it("treats expected errors by reason, and unexpected errors as failures", () => {
    const throws = () => {
      throw new EmbeddingError("unknown-token", "x");
    };
    expect(runCourseTest({ call: "", why: "", expected: { kind: "throws", problem: "unknown-token" }, run: throws }).pass).toBe(true);
    expect(runCourseTest({ call: "", why: "", expected: { kind: "throws", problem: "too-long" }, run: throws }).pass).toBe(false);
    expect(runCourseTest({ call: "", why: "", expected: { kind: "value", value: 1 }, run: throws })).toEqual({ pass: false, actual: "an error (unknown-token)" });
    expect(describeCourseExpected({ kind: "throws" })).toBe("an error");
  });
});
