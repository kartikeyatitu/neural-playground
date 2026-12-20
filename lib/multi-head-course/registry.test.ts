import { describe, expect, it } from "vitest";
import { gradeCandidate, runCourseTest } from "../course/course-tests";
import { MULTI_HEAD_COURSE_LESSON_IDS as IDS, MULTI_HEAD_COURSE_TESTS as TESTS, MULTI_HEAD_EXERCISES as EXERCISES, MULTI_HEAD_RUNNERS as RUNNERS } from "./registry";

describe("Multi-Head Attention reference tests", () => {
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
    const [first] = TESTS["split-heads"];
    if (!first) throw new Error("missing test");
    expect(runCourseTest({ ...first, expected: { kind: "value", value: [[[0]]] } }).pass).toBe(false);
    expect(runCourseTest({ ...first, expected: { kind: "throws" } }).pass).toBe(false);
  });
});

describe("Multi-Head Attention exercises", () => {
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

describe("Multi-Head Attention runners", () => {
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
    expect(value("configuration", ["8", "2", "", ""], "resolved")).toBe("d_k = 4, d_v = 4");
    expect(value("configuration", ["65", "65", "", ""], "buildable here")).toMatch(/^✗ invalid-heads/);
    expect(value("split-heads", ["1 2 3 4 5 6 7 8", "4"], "head 3")).toBe("[5, 6]");
    expect(value("head-projections", ["1 0 2 1; 0 1 1 0; 2 1 0 1", "1 0 0 1; 0 1 -1 0; 1 1 0 0; 0 -1 1 1", "2", "1"], "X·W_1")).toBe("[3, 1]  [1, 2]  [2, 0]");
    expect(value("packed-projections", ["1 0 2 1; 0 1 1 0; 2 1 0 1", "1 0 0 1; 0 1 -1 0; 1 1 0 0; 0 -1 1 1", "4"], "largest difference")).toMatch(/^0 /);
    expect(value("attention-per-head", RUNNERS["attention-per-head"].inputs.map((i) => i.defaultValue), "head 1 scale")).toBe("0.5");
    expect(value("masks", ["0 1 1", "yes"], "fullyMaskedRows")).toBe("[true, false, false]");
    expect(value("concatenation", ["1 2; 3 4", "5 6; 7 8"], "Concat")).toBe("[1, 2, 5, 6]  [3, 4, 7, 8]  [2 × 4]");
    expect(value("output-projection", ["0 0 0 0", "1 0 1 0; 0 1 0 1; 1 0 -1 0; 0 1 0 -1", "0.5 0 0 -0.5"], "output")).toBe("[0.5, 0, 0, −0.5]");
    expect(value("edge-cases", ["2 1 0", "0 0 0"], "weights")).toBe("[0, 0, 0]");
    expect(value("edge-cases", ["1000 999 998", "1 1 1"], "naive exp(s)")).toBe("[+∞, +∞, +∞]");
    expect(value("positions", ["1 0 1 0 0 1 0 1", "sinusoidal"], "X after positions")).toMatch(/^\[1, 1, 1,/);
  });

  it("reports library refusals as results, with the problem named", () => {
    expect(value("split-heads", ["1 2 3", "2"], "refused")).toMatch(/^✗ shape-mismatch/);
    expect(value("head-projections", ["1 0 2 1", "1 0 0 1; 0 1 -1 0; 1 1 0 0; 0 -1 1 1", "2", "3"], "refused")).toMatch(/^✗ invalid-heads/);
    expect(value("concatenation", ["1 2", "3"], "refused")).toMatch(/^✗ shape-mismatch/);
    expect(value("complete-layer", ["1 2 3", "no"], "refused")).toMatch(/^✗ shape-mismatch/);
    expect(value("cost", ["4", "8", "3", "1"], "refused")).toMatch(/^✗ invalid-heads/);
    expect(value("edge-cases", ["nan 1 0", "1 1 1"], "refused")).toMatch(/^✗ non-finite/);
  });

  it("refuses unreadable input with a message, never by evaluating it", () => {
    expect(RUNNERS["split-heads"].run(["1 2; x 4", "2"])).toEqual({ ok: false, message: "The packed matrix, row 1: “x” is not a number." });
    expect(RUNNERS.positions.run(["1 0", "constructor"]).ok).toBe(false);
    expect(RUNNERS.masks.run(["1 1 1", "maybe"]).ok).toBe(false);
    expect(RUNNERS.configuration.run(["8", "2", "1e3", ""]).ok).toBe(false);
  });
});
