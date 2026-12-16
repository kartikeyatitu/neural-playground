import { describe, expect, it } from "vitest";
import { EXAMPLE_POSITIONS } from "../../content/embeddings/example-data";
import { INITIAL_SCALE, addPositionToEmbedding, createLearnedPositionTable, lookupPosition, updatePositionRow } from "./learned";

const problem = (fn: () => unknown) => {
  try {
    fn();
  } catch (error) {
    return (error as { problem?: string }).problem;
  }
  return "no error";
};

describe("createLearnedPositionTable", () => {
  it("has one row per position and d columns of small values", () => {
    const table = createLearnedPositionTable(6, 4);
    expect(table).toHaveLength(6);
    for (const row of table) {
      expect(row).toHaveLength(4);
      for (const value of row) expect(Math.abs(value)).toBeLessThanOrEqual(INITIAL_SCALE);
    }
  });

  it("is repeatable for a seed and different for another seed", () => {
    expect(createLearnedPositionTable(4, 3, 7)).toEqual(createLearnedPositionTable(4, 3, 7));
    expect(createLearnedPositionTable(4, 3, 7)).not.toEqual(createLearnedPositionTable(4, 3, 8));
  });

  it("rejects invalid sizes", () => {
    expect(problem(() => createLearnedPositionTable(0, 4))).toBe("invalid-position");
    expect(problem(() => createLearnedPositionTable(5, 0))).toBe("invalid-dimension");
  });
});

describe("lookupPosition", () => {
  it("returns the row for a position", () => {
    expect(lookupPosition(EXAMPLE_POSITIONS, 3)).toEqual([0.1, -0.05, -0.05, 0.05]);
  });

  it("has no vector past the last row", () => {
    expect(problem(() => lookupPosition(EXAMPLE_POSITIONS, 5))).toBe("too-long");
    expect(problem(() => lookupPosition(EXAMPLE_POSITIONS, -1))).toBe("invalid-position");
  });
});

describe("addPositionToEmbedding", () => {
  it("adds component by component", () => {
    expect(addPositionToEmbedding([1, 2], [0.5, -1])).toEqual([1.5, 1]);
  });

  it("rejects mismatched, empty and non-finite vectors", () => {
    expect(problem(() => addPositionToEmbedding([1, 2], [1]))).toBe("length-mismatch");
    expect(problem(() => addPositionToEmbedding([], []))).toBe("empty-vector");
    expect(problem(() => addPositionToEmbedding([1, Number.NaN], [0, 0]))).toBe("non-finite");
  });
});

describe("updatePositionRow", () => {
  const table = [
    [0.1, -0.2],
    [0.05, 0.3],
    [-0.1, 0],
  ];

  it("moves only the used row against its gradient: P[p] − η·g", () => {
    const updated = updatePositionRow(table, 1, [0.5, -1], 0.1);
    expect(updated[1]?.[0]).toBeCloseTo(0.05 - 0.05, 12);
    expect(updated[1]?.[1]).toBeCloseTo(0.3 + 0.1, 12);
    expect(updated[0]).toEqual(table[0]);
    expect(updated[2]).toEqual(table[2]);
  });

  it("returns a new table and leaves the original unchanged", () => {
    const before = JSON.stringify(table);
    const updated = updatePositionRow(table, 0, [1, 1], 0.5);
    expect(JSON.stringify(table)).toBe(before);
    expect(updated).not.toBe(table);
    expect(updated[2]).not.toBe(table[2]);
  });

  it("refuses positions outside the table, mismatched gradients and bad learning rates", () => {
    expect(problem(() => updatePositionRow(table, 3, [1, 1], 0.1))).toBe("too-long");
    expect(problem(() => updatePositionRow(table, -1, [1, 1], 0.1))).toBe("invalid-position");
    expect(problem(() => updatePositionRow(table, 0, [1], 0.1))).toBe("length-mismatch");
    expect(problem(() => updatePositionRow(table, 0, [1, Number.NaN], 0.1))).toBe("non-finite");
    expect(problem(() => updatePositionRow(table, 0, [1, 1], 0))).toBe("invalid-learning-rate");
    expect(problem(() => updatePositionRow(table, 0, [1, 1], Number.POSITIVE_INFINITY))).toBe("invalid-learning-rate");
  });
});
