import { describe, expect, it } from "vitest";
import { gradeCandidate, runCourseTest } from "../course/course-tests";
import { LI_COURSE_LESSON_IDS as IDS, LI_COURSE_TESTS as TESTS, LI_EXERCISES as EXERCISES, LI_RUNNERS as RUNNERS, parseNumbers } from "./registry";

describe("LLM Inference reference tests", () => {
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
    const [first] = TESTS.softmax;
    if (!first) throw new Error("missing test");
    expect(runCourseTest({ ...first, expected: { kind: "value", value: [0.5, 0.5] } }).pass).toBe(false);
    expect(runCourseTest({ ...first, expected: { kind: "throws" } }).pass).toBe(false);
  });
});

describe("LLM Inference exercises", () => {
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

describe("LLM Inference runners", () => {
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

  it("prints the library's results for typed input", () => {
    expect(value("softmax", ["0 0"], "p")).toBe("[0.5, 0.5]");
    expect(value("greedy", ["1 4 2 4", ""], "greedy token (index)")).toBe("1");
    expect(value("greedy", ["1 4 2 4", "1"], "greedy token (index)")).toBe("3");
    expect(value("top-p", ["2 1.5 0.5 -1", "0.8"], "kept")).toBe("✓ ✓ ✗ ✗");
    expect(value("repetition-penalty", ["2 -2 1", "0 1", "2"], "penalised")).toBe("[1, −4, 1]");
    expect(value("cost", ["32 32 128", "4096 1", "2"], "GiB")).toBe("2.000");
    expect(value("latency", ["200 250 300 350"], "TPOT")).toBe("50 ms");
    expect(value("generation-loop", ["<bos> the cat", "2", "3", "8"], "stopped by")).toBe("eos");
    expect(value("cached-attention", ["<bos> the cat", "sat"], "max |cached − full|")).toMatch(/^0\.0e\+0$|e-1[0-9]$/);
  });

  it("reports library refusals as results, with the problem named", () => {
    expect(value("temperature", ["2 1 0", "0"], "refused")).toMatch(/^✗ invalid-scale/);
    expect(value("top-k", ["2 1 1 0", "0"], "refused")).toMatch(/^✗ invalid-dimension/);
    expect(value("greedy", ["1 2", "0 1"], "refused")).toMatch(/^✗ fully-masked/);
    expect(value("latency", ["100 90"], "refused")).toMatch(/^✗ invalid-scale/);
  });

  it("refuses unreadable input with a message, never by evaluating it", () => {
    expect(parseNumbers("1 x", "The logits").ok).toBe(false);
    expect(parseNumbers("constructor", "The logits").ok).toBe(false);
    expect(parseNumbers("1 2 3 4 5 6 7 8 9 10 11 12 13", "The logits").ok).toBe(false);
    expect(RUNNERS.sampling.run(["1 2", "x"]).ok).toBe(false);
    expect(RUNNERS["generation-loop"].run(["<bos> bird", "1", "1", "4"]).ok).toBe(false);
  });
});
