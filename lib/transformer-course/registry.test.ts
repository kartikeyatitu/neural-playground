import { describe, expect, it } from "vitest";
import { gradeCandidate, runCourseTest } from "../course/course-tests";
import { TB_COURSE_LESSON_IDS as IDS, TB_COURSE_TESTS as TESTS, TB_EXERCISES as EXERCISES, TB_RUNNERS as RUNNERS } from "./registry";

describe("Transformer Blocks reference tests", () => {
  it("has the twelve lessons of the course", () => {
    expect(IDS).toHaveLength(12);
  });

  it.each(IDS.map((id) => [id]))("all pass for %s", (id) => {
    const tests = TESTS[id];
    expect(tests.length).toBeGreaterThanOrEqual(8);
    for (const test of tests) expect(runCourseTest(test), `${id}: ${test.call}`).toMatchObject({ pass: true });
  });

  it.each(IDS.map((id) => [id]))("%s includes accepted and refused inputs, naming each problem", (id) => {
    const kinds = TESTS[id].map((test) => test.expected.kind);
    expect(kinds).toContain("value");
    expect(kinds).toContain("throws");
    for (const test of TESTS[id]) if (test.expected.kind === "throws") expect(test.expected.problem, `${id}: ${test.call}`).toBeTypeOf("string");
  });

  it("has unique calls within a lesson (they are list keys)", () => {
    for (const id of IDS) {
      const calls = TESTS[id].map((test) => test.call);
      expect(calls.filter((call, i) => calls.indexOf(call) !== i), id).toEqual([]);
    }
  });

  it("fails a test whose expected value is wrong (the checker is not vacuous)", () => {
    const [first] = TESTS.linear;
    if (!first) throw new Error("missing test");
    expect(runCourseTest({ ...first, expected: { kind: "value", value: [[[0]]] } }).pass).toBe(false);
    expect(runCourseTest({ ...first, expected: { kind: "throws" } }).pass).toBe(false);
  });
});

describe("Transformer Blocks exercises", () => {
  it.each(IDS.map((id) => [id]))("%s: exactly one candidate passes every case; each other fails one and names its bug", (id) => {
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

  it("puts the correct candidate in every position across the course", () => {
    const positions = IDS.map((id) => EXERCISES[id].candidates.findIndex((c) => c.bug === null));
    expect([...new Array(3).keys()].every((p) => positions.includes(p))).toBe(true);
  });
});

describe("Transformer Blocks runners", () => {
  it.each(IDS.map((id) => [id]))("%s runs its defaults and every sample without crashing", (id) => {
    const runner = RUNNERS[id];
    expect(runner.run(runner.inputs.map((input) => input.defaultValue)).ok, `${id} defaults`).toBe(true);
    for (const sample of runner.samples) {
      expect(sample.values, `${id}: ${sample.label}`).toHaveLength(runner.inputs.length);
      expect(() => runner.run(sample.values)).not.toThrow();
    }
  });

  const value = (id: (typeof IDS)[number], values: readonly string[], label: string) => {
    const out = RUNNERS[id].run(values);
    return out.ok ? out.rows.find((r) => r.label === label)?.value : `error: ${out.message}`;
  };

  it("prints the library's results for the lesson inputs", () => {
    expect(value("linear", ["1 2", "1 0 2; 0 1 -1", "10 0 -1"], "x·W + b")).toBe("[11, 2, −1]");
    expect(value("ffn", ["1 2 3 4", "relu"], "FFN(x)")).toBe("[0.5, 1, 1.5, 2]");
    expect(value("residual", ["1 2 3 4", "0.5 -2 1 0"], "x + f(x)")).toBe("[1.5, 0, 4, 4]");
    expect(value("layer-norm", ["1 2 3 4; 2 0 -2 0", "", ""], "μ per token")).toBe("[2.5, 0]");
    expect(value("rms-norm", ["3 4"], "mean(x²)")).toBe("[12.5]");
    expect(value("cost", ["768", "12", "3072", "standard layer", "1024 12"], "per block")).toMatch(/^7,087,872/);
    expect(value("edge-cases", ["3 3 3", "0.00001"], "LayerNorm(x)")).toBe("[0, 0, 0]");
  });

  it("reports library refusals as results, with the problem named", () => {
    expect(value("linear", ["1 2", "1 0; 0 1; 1 1", ""], "refused")).toMatch(/^✗ shape-mismatch/);
    expect(value("stacking", ["1 2 3 4", "13", "pre"], "refused")).toMatch(/^✗ invalid-dimension/);
    expect(value("edge-cases", ["1 2", "0"], "refused")).toMatch(/^✗ invalid-scale/);
    expect(value("cost", ["10", "3", "40", "standard layer", "8 1"], "refused")).toMatch(/^✗ invalid-heads/);
  });

  it("refuses unreadable input with a message, never by evaluating it", () => {
    expect(RUNNERS.linear.run(["1 x", "1", ""]).ok).toBe(false);
    expect(RUNNERS.ffn.run(["1 2 3 4", "constructor"]).ok).toBe(false);
    expect(RUNNERS.stacking.run(["1 2 3 4", "2", "sideways"]).ok).toBe(false);
  });
});
