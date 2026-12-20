import { describe, expect, it } from "vitest";
import { gradeCandidate, runCourseTest } from "../course/course-tests";
import { TA_COURSE_LESSON_IDS as IDS, TA_COURSE_TESTS as TESTS, TA_EXERCISES as EXERCISES, TA_RUNNERS as RUNNERS, parseTokens } from "./registry";

describe("Transformer Architectures reference tests", () => {
  it("has the ten lessons of the course", () => {
    expect(IDS).toHaveLength(10);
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
    const [first] = TESTS.configuration;
    if (!first) throw new Error("missing test");
    expect(runCourseTest({ ...first, expected: { kind: "value", value: { dModel: 4 } } }).pass).toBe(false);
    expect(runCourseTest({ ...first, expected: { kind: "throws" } }).pass).toBe(false);
  });
});

describe("Transformer Architectures exercises", () => {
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

describe("Transformer Architectures runners", () => {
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

  it("prints the library's results for typed sequences", () => {
    expect(value("configuration", ["the cat sat"], "token ids")).toBe("[3, 4, 6]");
    expect(value("configuration", ["the cat sat"], "shape")).toBe("[3 × 8]");
    expect(value("encoder-masks", ["the cat <pad>"], "mask")).toBe("✓ ✓ ✗  ✓ ✓ ✗  ✓ ✓ ✗");
    expect(value("causal-masks", ["<bos> a cat sat"], "allowed pairs")).toBe("10 of 16");
    expect(value("cross-attention", ["the cat sat on the mat <pad>", "<bos> a cat sat"], "Q / K / V shapes")).toBe("[4 × 8] / [7 × 8] / [7 × 8]");
    expect(value("encoder-decoder", ["cat", "<bos> a cat sat on the"], "cross weights per layer")).toBe("[6 × 1]");
    expect(value("testing", ["768", "12", "3072", "50257", "12 12", "yes"], "decoder-only")).toMatch(/^123,653,376 /);
  });

  it("reports library refusals as results, with the problem named", () => {
    expect(value("encoder-masks", ["<pad> <pad>"], "fully masked rows")).toBe("0, 1");
    expect(value("testing", ["10", "3", "40", "100", "1 1", "no"], "decoder-only")).toBeUndefined();
    expect(value("testing", ["10", "3", "40", "100", "1 1", "no"], "refused")).toMatch(/^✗ invalid-heads/);
  });

  it("refuses words outside the vocabulary and unreadable input, never evaluating it", () => {
    expect(parseTokens("the bird").ok).toBe(false);
    expect(parseTokens("constructor").ok).toBe(false);
    expect(parseTokens("a a a a a a a a a").ok).toBe(false);
    expect(RUNNERS.testing.run(["768", "12", "3072", "50257", "12", "yes"]).ok).toBe(false);
    expect(RUNNERS["vocabulary-head"].run([""]).ok).toBe(false);
  });
});
