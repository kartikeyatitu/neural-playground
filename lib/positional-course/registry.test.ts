import { describe, expect, it } from "vitest";
import { gradeCandidate, runCourseTest } from "../course/course-tests";
import { COURSE_LESSON_IDS, COURSE_TESTS, EXERCISES, PIPELINE_MODEL, RUNNERS, parseAngle } from "./registry";

describe("reference tests", () => {
  it.each(COURSE_LESSON_IDS.map((id) => [id]))("all pass for %s", (id) => {
    const tests = COURSE_TESTS[id];
    expect(tests.length).toBeGreaterThanOrEqual(8);
    for (const test of tests) expect(runCourseTest(test), `${id}: ${test.call}`).toMatchObject({ pass: true });
  });

  it.each(COURSE_LESSON_IDS.map((id) => [id]))("%s includes valid inputs and refused inputs", (id) => {
    const kinds = COURSE_TESTS[id].map((test) => test.expected.kind);
    expect(kinds).toContain("value");
    expect(kinds).toContain("throws");
  });

  it("names the problem for every refused input", () => {
    for (const id of COURSE_LESSON_IDS) {
      for (const test of COURSE_TESTS[id]) {
        if (test.expected.kind === "throws") expect(test.expected.problem, `${id}: ${test.call}`).toBeTypeOf("string");
      }
    }
  });

  it("has unique calls within a lesson (they are list keys)", () => {
    for (const id of COURSE_LESSON_IDS) {
      const calls = COURSE_TESTS[id].map((test) => test.call);
      expect(calls.filter((call, i) => calls.indexOf(call) !== i), id).toEqual([]);
    }
  });
});

describe("exercises", () => {
  it.each(COURSE_LESSON_IDS.map((id) => [id]))("%s: exactly one candidate passes every case; each other fails at least one and names its bug", (id) => {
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

  it("lesson 10's wrong ordering (rotate X, then project) loses the offset-only property", () => {
    const X = (tokens: readonly ("dog" | "bites" | "man" | "big")[]) => tokens.map((t) => PIPELINE_MODEL.embeddings[PIPELINE_MODEL.vocabulary.indexOf(t)] ?? []);
    const wrong = (tokens: readonly ("dog" | "bites" | "man" | "big")[], i: number, j: number) => {
      const candidate = EXERCISES.pipeline.candidates.find((c) => c.id === "v1");
      return (candidate?.run([X(tokens), PIPELINE_MODEL.wq, PIPELINE_MODEL.wk]) as number[][])[i]?.[j] ?? Number.NaN;
    };
    expect(Math.abs(wrong(["dog", "bites"], 0, 1) - wrong(["man", "big", "dog", "bites"], 2, 3))).toBeGreaterThan(1e-3);
  });

  it("returns null for an unknown candidate", () => {
    expect(gradeCandidate(EXERCISES.sinusoidal, "v9")).toBeNull();
  });
});

describe("runners", () => {
  const run = (id: (typeof COURSE_LESSON_IDS)[number], values: readonly string[]) => RUNNERS[id].run(values);
  const rows = (output: ReturnType<typeof run>) => (output.ok ? output.rows : []);
  const value = (output: ReturnType<typeof run>, label: string) => rows(output).find((row) => row.label === label)?.value;

  it.each(COURSE_LESSON_IDS.map((id) => [id]))("%s runs its defaults and every sample without throwing", (id) => {
    const runner = RUNNERS[id];
    expect(runner.run(runner.inputs.map((input) => input.defaultValue)).ok).toBe(true);
    for (const sample of runner.samples) expect(() => runner.run(sample.values), sample.label).not.toThrow();
  });

  it("position vectors: numbers tokens from 0 and reports validation results", () => {
    expect(value(run("position-vectors", ["the dog bites the man", "0.05, 0, 0.1, -0.05", "4"]), "positionIndices")).toBe("[0, 1, 2, 3, 4]");
    expect(value(run("position-vectors", ["a b", "1, 2, 3", "4"]), "createPositionVector")).toMatch(/^✗ length-mismatch/);
    expect(value(run("position-vectors", ["a", "1, x", "2"]), "position vector")).toMatch(/^✗/);
    expect(run("position-vectors", ["", "1", "1"]).ok).toBe(false);
    expect(run("position-vectors", ["a", "1", "four"]).ok).toBe(false);
  });

  it("sinusoidal: shows frequency, angle and value for each dimension", () => {
    const output = run("sinusoidal", ["2", "4"]);
    expect(value(output, "dim 1: cos, pair 0")).toContain("cos(angle) = −0.416147");
    expect(value(output, "dim 2: sin, pair 1")).toContain("ω = 10000^(−2/4) = 0.01");
    expect(value(run("sinusoidal", ["2", "5"]), "odd d_model")).toContain("Dimension 4");
    expect(run("sinusoidal", ["2", "17"]).ok).toBe(false);
    expect(run("sinusoidal", ["-1", "4"]).ok).toBe(false);
  });

  it("encoding matrix: prints the shape, the rows and the selected cell", () => {
    const output = run("encoding-matrix", ["6", "8", "5, 3"]);
    expect(value(output, "shape")).toBe("6 × 8 (48 values)");
    expect(rows(output).filter((row) => row.label.startsWith("row "))).toHaveLength(6);
    expect(value(output, "M[5][3]")).toContain("= 0.877583");
    expect(value(run("encoding-matrix", ["3", "2", "3, 0"]), "selected cell")).toMatch(/^✗/);
    expect(value(run("encoding-matrix", ["3", "2", "0, 2"]), "selected cell")).toMatch(/no column 2/);
    expect(value(run("encoding-matrix", ["2048", "512", "0, 0"]), "other rows")).toMatch(/Too many/);
    expect(run("encoding-matrix", ["0", "4", "0, 0"]).ok).toBe(false);
    expect(run("encoding-matrix", ["5000", "4", "0, 0"]).ok).toBe(false);
  });

  it("adding positions: shows E, PE and X for every token and flags repeated tokens", () => {
    const output = run("adding-positions", ["the dog bites the man"]);
    expect(value(output, "0 dog: = X")).toBeUndefined();
    // dog at position 1: [0.9 + sin 1, 0.1 + cos 1, 0.3 + sin 0.01, −0.2 + cos 0.01].
    expect(value(output, "1 dog: = X")).toBe("[1.7415, 0.6403, 0.3100, 0.8000]");
    expect(value(output, "“the” at 0 and 3")).toMatch(/different X/);
    expect(run("adding-positions", ["the cat"]).ok).toBe(false);
    expect(run("adding-positions", [""]).ok).toBe(false);
  });

  it("learned positions: prints the table, adds each row, and stops at the table's length", () => {
    const output = run("learned-positions", ["the dog", "6", "1"]);
    expect(value(output, "table shape")).toMatch(/^6 × 4: 24 values/);
    expect(rows(output).filter((row) => row.label.startsWith("P["))).toHaveLength(6);
    expect(value(output, "1 dog: E + P[1]")).toMatch(/^\[0\.9000, 0\.1000, 0\.3000, −0\.2000\] \+ /);
    expect(value(run("learned-positions", ["the big dog bites the man", "4", "1"]), "4 the")).toMatch(/^✗ too-long/);
    expect(run("learned-positions", ["the cat", "4", "1"]).ok).toBe(false);
    expect(run("learned-positions", ["the", "17", "1"]).ok).toBe(false);
    expect(run("learned-positions", ["the", "0", "1"]).ok).toBe(false);
  });

  it("rotation: shows the matrix and working, and cleans up rounding residue", () => {
    const quarter = run("rotation", ["1, 0", "pi/2"]);
    expect(value(quarter, "rotated point")).toBe("(0, 1)");
    expect(value(quarter, "rounding")).toMatch(/cannot store π exactly/);
    const half = run("rotation", ["2, 1", "0.5"]);
    expect(value(half, "x′ = x cos θ − y sin θ")).toBe("2 × 0.877583 − 1 × 0.479426 = 1.27574");
    expect(value(half, "rounding")).toBeUndefined();
    expect(value(run("rotation", ["1, 0", "-pi/2"]), "θ")).toContain("clockwise");
    expect(run("rotation", ["1, 2, 3", "1"]).ok).toBe(false);
    expect(run("rotation", ["1, 0", "abc"]).ok).toBe(false);
  });

  it("parses angles as decimals or multiples of π without evaluating text", () => {
    expect(parseAngle("0.5")).toBe(0.5);
    expect(parseAngle("−1.2")).toBe(-1.2);
    expect(parseAngle("pi/2")).toBeCloseTo(Math.PI / 2, 15);
    expect(parseAngle("-3pi/4")).toBeCloseTo((-3 * Math.PI) / 4, 15);
    expect(parseAngle("2π")).toBeCloseTo(2 * Math.PI, 15);
    expect(parseAngle("pi/0")).toBeNull();
    expect(parseAngle("Math.PI")).toBeNull();
    expect(parseAngle("")).toBeNull();
  });

  it("rope: one row per pair with its frequency, angle and rotated pair", () => {
    const output = run("rope", ["1, 0, 1, 0, 1, 0, 1, 0", "3", "10000", "interleaved"]);
    expect(rows(output).filter((row) => row.label.startsWith("pair "))).toHaveLength(4);
    expect(value(output, "pair 1: dims 2, 3")).toContain("θ1 = 10000^(−2/8) = 0.1 · angle = 3 × θ1 = 0.3 rad");
    expect(value(run("rope", ["1, 1, 0, 0", "1", "10000", "split-half"]), "pair 0: dims 0, 2")).toBeDefined();
    expect(run("rope", ["1, 2, 3", "1", "10000", "interleaved"]).ok).toBe(false);
    expect(run("rope", ["1, 0", "1", "1", "interleaved"]).ok).toBe(false);
    expect(run("rope", ["1, 0", "1", "10000", "diagonal"]).ok).toBe(false);
  });

  it("rope query/key: scores before and after rotation, scaled by √d_k", () => {
    const output = run("rope-query-key", ["1, 0.5, 0.2, -0.4", "0.8, 0.6, -0.3, 0.5", "2", "5"]);
    expect(value(output, "q · k (no rotation)")).toBe("0.84; scaled: 0.84 / 2 = 0.42");
    expect(value(output, "scaled score")).toBe("q′ · k′ / √d_k = −1.3765 / 2 = −0.688249");
    expect(value(output, "offset n − m")).toBe("3");
    expect(value(run("rope-query-key", ["1, 0.5, 0.2, -0.4", "0.8, 0.6, -0.3, 0.5", "3", "3"]), "q′ · k′")).toMatch(/^0\.84 /);
    expect(run("rope-query-key", ["1, 0", "1, 0, 0", "0", "1"]).ok).toBe(false);
  });

  it("relative position: equal scores under a common shift, different when only one moves", () => {
    const output = run("relative-position", ["1, 0.5, 0.2, -0.4", "0.8, 0.6, -0.3, 0.5", "0", "1", "500"]);
    expect(value(output, "match (relative tolerance 1e-9)")).toMatch(/^✓/);
    expect(value(output, "difference")).toMatch(/rounding error/);
    expect(value(output, "only the key moves: score(0, 501)")).toMatch(/different/);
    expect(value(run("relative-position", ["3000, -1200, 2500, 4000", "-2200, 3100, 1800, 2700", "0", "1", "500"]), "match (relative tolerance 1e-9)")).toMatch(/^✓/);
    expect(value(run("relative-position", ["1, 0.5, 0.2, -0.4", "0.8, 0.6, -0.3, 0.5", "5", "2", "10"]), "same offset, other places")).toContain("(0, −3): no such position");
  });

  it("pipeline: every step for each method, and the score's working", () => {
    const rope = run("pipeline", ["the dog bites the man", "rope", "1, 4"]);
    expect(value(rope, "token IDs")).toBe("the → 0, dog → 1, bites → 2, the → 0, man → 3");
    expect(value(rope, "shapes")).toBe("X [5, 4] · Wq [4, 2] → Q [5, 2]; scores [5, 5]");
    expect(value(rope, "1 dog: X")).toContain("= E, nothing added");
    expect(value(rope, "score[1][4] (dog → man)")).toMatch(/\/ √2 = /);
    const none = run("pipeline", ["the dog bites the man", "none", "0, 3"]);
    expect(value(none, "scores row 0 (the)")).toBe(value(none, "scores row 3 (the)"));
    expect(value(none, "0 the: RoPE q′, k′")).toBeUndefined();
    expect(value(run("pipeline", ["the dog", "sinusoidal", "0, 1"]), "1 dog: X")).toContain("+ [0.8415, 0.5403, 0.0100, 1.0000]");
    expect(run("pipeline", ["the big dog bites the big man the dog", "learned", "0, 1"]).ok).toBe(false);
    expect(run("pipeline", ["the dog", "alibi", "0, 1"]).ok).toBe(false);
    expect(value(run("pipeline", ["the dog", "rope", "0, 9"]), "selected score")).toMatch(/from 0 to 1/);
  });
});
