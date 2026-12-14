import { describe, expect, it } from "vitest";
import { MAX_COMPONENTS, REFERENCE_TESTS, describeDotProduct, describeExpected, formatWorking, parseVectorText, runReferenceTest, runVectors } from "./runtime";

describe("parseVectorText", () => {
  it("accepts commas, spaces, brackets and a typographic minus", () => {
    expect(parseVectorText("1, 3")).toEqual({ ok: true, vector: [1, 3] });
    expect(parseVectorText("[1, 3]")).toEqual({ ok: true, vector: [1, 3] });
    expect(parseVectorText("  1   3 ")).toEqual({ ok: true, vector: [1, 3] });
    expect(parseVectorText("−0.5, 2, .25")).toEqual({ ok: true, vector: [-0.5, 2, 0.25] });
  });

  it("rejects empty input, too many components and non-numbers, naming the problem", () => {
    expect(parseVectorText("")).toMatchObject({ ok: false, reason: "empty" });
    expect(parseVectorText("[ ]")).toMatchObject({ ok: false, reason: "empty" });
    expect(parseVectorText(Array.from({ length: MAX_COMPONENTS + 1 }, () => "1").join(","))).toMatchObject({ ok: false, reason: "too-many" });
    expect(parseVectorText("1, abc")).toEqual({ ok: false, reason: "not-a-number", detail: "“abc” is not a number." });
    expect(parseVectorText("1e3")).toMatchObject({ ok: false, reason: "not-a-number" });
    expect(parseVectorText("NaN")).toMatchObject({ ok: false, reason: "not-a-number" });
    expect(parseVectorText("Infinity")).toMatchObject({ ok: false, reason: "not-a-number" });
  });
});

describe("runVectors", () => {
  it("reports the lesson's worked example: A = [1, 3], B = [3, 1]", () => {
    const result = runVectors("1, 3", "3, 1");
    if (!result.ok) throw new Error(result.detail);
    const { report } = result;
    expect(report.dimensionA).toBe(2);
    expect(report.dimensionB).toBe(2);
    expect(report.magnitudeA).toBe(Math.sqrt(10));
    expect(report.magnitudeB).toBe(Math.sqrt(10));
    expect(report.workingA).toEqual({ squares: [1, 9], sumOfSquares: 10, value: Math.sqrt(10) });
    expect(report.dot?.value).toBe(6);
    expect(report.dot?.terms).toEqual([
      { a: 1, b: 3, product: 3 },
      { a: 3, b: 1, product: 3 },
    ]);
    expect(report.dot?.meaning).toMatch(/^Positive/);
    expect(report.dotProblem).toBeNull();
  });

  it("still reports dimensions and magnitudes when the dimensions differ", () => {
    const result = runVectors("1, 2, 2", "3, 4");
    if (!result.ok) throw new Error(result.detail);
    expect(result.report.dot).toBeNull();
    expect(result.report.dotProblem).toBe("dimension-mismatch");
    expect(result.report.magnitudeA).toBe(3);
    expect(result.report.magnitudeB).toBe(5);
  });

  it("says which vector could not be read", () => {
    expect(runVectors("1, x", "3, 1")).toEqual({ ok: false, which: "A", detail: "“x” is not a number." });
    expect(runVectors("1, 3", "")).toMatchObject({ ok: false, which: "B" });
  });
});

describe("formatWorking", () => {
  it("keeps small values exact and trims floating-point noise", () => {
    expect(formatWorking(0.05 * 0.05)).toBe("0.0025");
    expect(formatWorking(0.01 + 0.09 + 0.04 + 0.0025)).toBe("0.1425");
    expect(formatWorking(0.1 * 0.8)).toBe("0.08"); // raw value is 0.08000000000000002
    expect(formatWorking(-0.03)).toBe("−0.03");
    expect(formatWorking(10)).toBe("10");
    expect(formatWorking(-0)).toBe("0");
  });
});

describe("describeDotProduct", () => {
  it("describes the sign geometrically", () => {
    expect(describeDotProduct(6)).toMatch(/^Positive/);
    expect(describeDotProduct(0)).toMatch(/^Zero/);
    expect(describeDotProduct(-6)).toMatch(/^Negative/);
  });
});

describe("REFERENCE_TESTS", () => {
  it("all pass against the lesson's functions", () => {
    for (const test of REFERENCE_TESTS) expect(runReferenceTest(test), test.call).toMatchObject({ pass: true });
  });

  it("cover dimensions, dot product, magnitude, mismatch, empty and non-finite input", () => {
    const calls = REFERENCE_TESTS.map((test) => test.call).join(" ");
    for (const fragment of ["dimension(", "dotProduct([1, 3], [3, 1])", "magnitude([1, 3])", "[1, 2], [1]", "createVector([])", "NaN"]) {
      expect(calls).toContain(fragment);
    }
  });

  it("reports a wrong expectation as a failure, with what actually happened", () => {
    const wrong = { call: "x", expected: { kind: "value" as const, value: 7 }, why: "", run: () => 6 };
    expect(runReferenceTest(wrong)).toEqual({ pass: false, actual: "6" });
    const wrongError = { call: "x", expected: { kind: "throws" as const, problem: "empty" as const }, why: "", run: () => 1 };
    expect(runReferenceTest(wrongError)).toEqual({ pass: false, actual: "1" });
  });

  it("describes expectations for display", () => {
    expect(describeExpected({ kind: "value", value: Math.sqrt(10), display: "√10 ≈ 3.1623" })).toBe("√10 ≈ 3.1623");
    expect(describeExpected({ kind: "throws", problem: "dimension-mismatch" })).toBe("VectorError (dimension-mismatch)");
  });
});
