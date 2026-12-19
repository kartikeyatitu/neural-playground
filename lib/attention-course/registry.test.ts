import { describe, expect, it } from "vitest";
import { gradeCandidate, runCourseTest } from "../course/course-tests";
import { COURSE_LESSON_IDS, COURSE_TESTS, EXERCISES, RUNNERS } from "./registry";
import { parseFlags, parseMatrix, parseNumber, parseRow } from "./runtime";

describe("reference tests", () => {
  it.each(COURSE_LESSON_IDS.map((id) => [id]))("all pass for %s", (id) => {
    const tests = COURSE_TESTS[id];
    expect(tests.length).toBeGreaterThanOrEqual(8);
    for (const test of tests) expect(runCourseTest(test), `${id}: ${test.call}`).toMatchObject({ pass: true });
  });

  it.each(COURSE_LESSON_IDS.map((id) => [id]))("%s includes valid inputs and refused inputs, naming each problem", (id) => {
    const kinds = COURSE_TESTS[id].map((test) => test.expected.kind);
    expect(kinds).toContain("value");
    expect(kinds).toContain("throws");
    for (const test of COURSE_TESTS[id]) {
      if (test.expected.kind === "throws") expect(test.expected.problem, `${id}: ${test.call}`).toBeTypeOf("string");
    }
  });

  it("has unique calls within a lesson (they are list keys)", () => {
    for (const id of COURSE_LESSON_IDS) {
      const calls = COURSE_TESTS[id].map((test) => test.call);
      expect(calls.filter((call, i) => calls.indexOf(call) !== i), id).toEqual([]);
    }
  });

  it("fails a test whose expected value is wrong (the checker is not vacuous)", () => {
    const [first] = COURSE_TESTS.transpose;
    if (!first) throw new Error("missing test");
    expect(runCourseTest({ ...first, expected: { kind: "value", value: [[1, 2, 3], [4, 5, 6]] } }).pass).toBe(false);
    expect(runCourseTest({ ...first, expected: { kind: "throws" } }).pass).toBe(false);
  });
});

describe("exercises", () => {
  it.each(COURSE_LESSON_IDS.map((id) => [id]))("%s: exactly one candidate passes every case; each other fails one and names its bug", (id) => {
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
      expect(candidate.bug?.length ?? 0).toBeGreaterThan(20);
    }
  });

  it("puts the correct candidate in different positions across the course", () => {
    const positions = COURSE_LESSON_IDS.map((id) => EXERCISES[id].candidates.findIndex((c) => c.bug === null));
    expect(positions.filter((p, i) => positions.indexOf(p) === i).sort()).toEqual([0, 1, 2]);
  });

  it("explains a failure with the expected value, the actual value and the bug", () => {
    const grade = gradeCandidate(EXERCISES["causal-mask"], "v1");
    const failed = grade?.results.find((r) => !r.pass);
    expect(failed?.explanation).toMatch(/^Expected .*, got .*blocks the diagonal/);
  });

  it("returns null for an unknown candidate", () => {
    expect(gradeCandidate(EXERCISES.softmax, "v9")).toBeNull();
  });
});

describe("runners", () => {
  it.each(COURSE_LESSON_IDS.map((id) => [id]))("%s runs its defaults and every sample without crashing", (id) => {
    const runner = RUNNERS[id];
    const defaults = runner.inputs.map((input) => input.defaultValue);
    expect(runner.run(defaults).ok, `${id} defaults`).toBe(true);
    for (const sample of runner.samples) {
      expect(sample.values, `${id}: ${sample.label}`).toHaveLength(runner.inputs.length);
      expect(() => runner.run(sample.values)).not.toThrow();
    }
  });

  const value = (id: (typeof COURSE_LESSON_IDS)[number], values: readonly string[], label: string) => {
    const out = RUNNERS[id].run(values);
    return out.ok ? out.rows.find((r) => r.label === label)?.value : `error: ${out.message}`;
  };

  it("reports library refusals as results, with the problem named", () => {
    expect(value("data-types", ["1 2 3; 4 5"], "refused")).toMatch(/^✗ ragged-matrix/);
    expect(value("matrix-multiply", ["1 2 3", "1; 2"], "refused")).toMatch(/^✗ shape-mismatch/);
    expect(value("softmax", ["-inf, -inf"], "refused")).toMatch(/^✗ fully-masked/);
    expect(value("scaling", ["0 4 3", "4", "0"], "refused")).toMatch(/^✗ invalid-scale/);
  });

  it("prints the lesson's numbers for the lesson inputs", () => {
    expect(value("matrix-multiply", ["1 2 3; 4 5 6", "7 8; 9 10; 11 12"], "[0][0]")).toBe("row 0 of A · column 0 of B = 1·7 + 2·9 + 3·11 = 58");
    expect(value("attention-scores", ["1 1 1 1; -2 0 2 0; 0 0 2 1", "-1 -1 1 1; 2 0 2 0; 1 -1 2 1"], "symmetric?")).toBe("no");
    expect(value("softmax", ["1000, 999, 998"], "naive exp(x)")).toBe("[+∞, +∞, +∞]");
    expect(value("softmax", ["0, 2, 1.5"], "weights")).toBe("[0.0777, 0.5741, 0.3482]");
    expect(value("causal-mask", ["3"], "query 0")).toBe("✓ ✗ ✗   keys 0…0");
    expect(value("padding-mask", ["0 1 1", "yes"], "fullyMaskedRows")).toBe("[true, false, false]");
    expect(value("weighted-sum", ["0.5, 0.25, 0.25", "0 3; 4 2; 2 3"], "output")).toBe("[1.5, 2.75]");
    expect(value("edge-cases", ["0 1 1", "causal"], "any NaN?")).toBe("no");
    expect(value("positions", ["1 0 1; 0 2 0; 1 1 0", "rope"], "position vectors added")).toBe("none");
  });

  it("refuses unreadable input with a message, never by evaluating it", () => {
    expect(RUNNERS.transpose.run(["1 2; x 4"])).toEqual({ ok: false, message: "The matrix, row 1: “x” is not a number." });
    expect(RUNNERS["scaled-dot-product"].run(["1", "1", "1", "upper"]).ok).toBe(false);
    expect(RUNNERS.positions.run(["1 0 1", "toString"]).ok).toBe(false);
  });
});

describe("runtime parsing", () => {
  it("reads numbers, infinities and NaN as text", () => {
    expect(parseNumber("−2.5")).toBe(-2.5);
    expect(parseNumber("1e3")).toBe(1000);
    expect(parseNumber("-inf")).toBe(-Infinity);
    expect(parseNumber("nan")).toBeNaN();
    expect(parseNumber("2+2")).toBeNull();
  });

  it("reads rows, matrices and flags, with limits", () => {
    expect(parseRow("[1, 2 3]")).toEqual({ ok: true, value: [1, 2, 3] });
    expect(parseMatrix("1 2; 3 4")).toEqual({ ok: true, value: [[1, 2], [3, 4]] });
    expect(parseMatrix(Array.from({ length: 9 }, () => "1").join(";")).ok).toBe(false);
    expect(parseFlags("1 0 true no")).toEqual({ ok: true, value: [true, false, true, false] });
    expect(parseFlags("1 maybe").ok).toBe(false);
  });
});
