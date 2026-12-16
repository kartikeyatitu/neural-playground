import { describe, expect, it } from "vitest";
import { PositionalError } from "./errors";
import { createSinusoidalEncoding, createPositionalEncodingMatrix } from "./sinusoidal";
import { MAX_SEQUENCE_LENGTH } from "./validate";
import { addPositionalEncodings, createPositionVector, positionIndices } from "./vectors";

const problemOf = (run: () => unknown) => {
  try {
    run();
  } catch (error) {
    return error instanceof PositionalError ? error.problem : "other";
  }
  return "none";
};

describe("positionIndices", () => {
  it("counts from 0 to length − 1", () => {
    expect(positionIndices(1)).toEqual([0]);
    expect(positionIndices(5)).toEqual([0, 1, 2, 3, 4]);
  });

  it("gives one index per token, each one more than the last", () => {
    const indices = positionIndices(100);
    expect(indices).toHaveLength(100);
    expect(indices.every((position, i) => position === i)).toBe(true);
  });

  it("refuses lengths that are not whole numbers of at least 1, or too long", () => {
    expect(problemOf(() => positionIndices(0))).toBe("invalid-position");
    expect(problemOf(() => positionIndices(-3))).toBe("invalid-position");
    expect(problemOf(() => positionIndices(2.5))).toBe("invalid-position");
    expect(problemOf(() => positionIndices(Number.NaN))).toBe("invalid-position");
    expect(problemOf(() => positionIndices(MAX_SEQUENCE_LENGTH + 1))).toBe("too-long");
  });
});

describe("createPositionVector", () => {
  it("accepts exactly d_model finite numbers and returns a copy", () => {
    const input = [0.05, 0, 0.1, -0.05];
    const vector = createPositionVector(input, 4);
    expect(vector).toEqual(input);
    expect(vector).not.toBe(input);
  });

  it("accepts a one-dimensional vector", () => {
    expect(createPositionVector([0.5], 1)).toEqual([0.5]);
  });

  it("refuses a vector whose length differs from d_model, either way", () => {
    expect(problemOf(() => createPositionVector([1, 2, 3], 4))).toBe("length-mismatch");
    expect(problemOf(() => createPositionVector([1, 2, 3, 4, 5], 4))).toBe("length-mismatch");
  });

  it("refuses empty vectors, non-finite values and invalid d_model", () => {
    expect(problemOf(() => createPositionVector([], 2))).toBe("empty-vector");
    expect(problemOf(() => createPositionVector([1, Number.NaN], 2))).toBe("non-finite");
    expect(problemOf(() => createPositionVector([1, Number.POSITIVE_INFINITY], 2))).toBe("non-finite");
    expect(problemOf(() => createPositionVector([1], 0))).toBe("invalid-dimension");
    expect(problemOf(() => createPositionVector([1], 1.5))).toBe("invalid-dimension");
  });
});

describe("addPositionalEncodings", () => {
  const E = [
    [0.9, 0.1, 0.3, -0.2],
    [-0.1, 0.8, -0.3, 0.4],
  ];

  it("adds row i of the positional matrix to token i", () => {
    const PE = createPositionalEncodingMatrix(2, 4);
    const X = addPositionalEncodings(E, PE);
    X.forEach((row, i) => row.forEach((value, k) => expect(value).toBeCloseTo((E[i]?.[k] ?? 0) + (PE[i]?.[k] ?? 0), 12)));
    // Position 0 of a sinusoidal table is [0, 1, 0, 1].
    expect(X[0]).toEqual([0.9, 1.1, 0.3, 0.8]);
  });

  it("gives a repeated token a different input at each position", () => {
    const the = [0.1, -0.3, 0.2, 0.05];
    const X = addPositionalEncodings([the, the], createPositionalEncodingMatrix(2, 4));
    expect(X[0]).not.toEqual(X[1]);
  });

  it("is the same as adding each position's encoding on its own", () => {
    const X = addPositionalEncodings(E, createPositionalEncodingMatrix(10, 4));
    E.forEach((row, i) => expect(X[i]).toEqual(row.map((v, k) => v + (createSinusoidalEncoding(i, 4)[k] ?? 0))));
  });

  it("uses only as many rows as there are tokens", () => {
    expect(addPositionalEncodings([[1, 1]], [[0.5, 0], [9, 9]])).toEqual([[1.5, 1]]);
  });

  it("refuses an empty sequence, too few positions, and mismatched widths", () => {
    expect(problemOf(() => addPositionalEncodings([], [[0, 1]]))).toBe("empty-sequence");
    expect(problemOf(() => addPositionalEncodings(E, [[0, 1, 0, 1]]))).toBe("too-long");
    expect(problemOf(() => addPositionalEncodings([[1, 2]], [[1, 2, 3]]))).toBe("length-mismatch");
    expect(problemOf(() => addPositionalEncodings([[]], [[1]]))).toBe("empty-vector");
    expect(problemOf(() => addPositionalEncodings([[1, Number.NaN]], [[0, 1]]))).toBe("non-finite");
  });
});
