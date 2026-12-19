import { describe, expect, it } from "vitest";
import { aggregateValues, valueContributions, weightedSum } from "./aggregation";
import { matrixMultiply } from "./matrix";
import { problemOf, randomMatrix, seededRandom } from "./test-support";

const V = [
  [0, 3],
  [4, 2],
  [2, 3],
];

describe("weightedSum", () => {
  it("mixes the value rows by their weights", () => {
    // 0.5·[0,3] + 0.25·[4,2] + 0.25·[2,3] = [0,1.5] + [1,0.5] + [0.5,0.75] = [1.5, 2.75].
    expect(weightedSum([0.5, 0.25, 0.25], V)).toEqual([1.5, 2.75]);
  });

  it("returns a value row unchanged when it has all the weight", () => {
    expect(weightedSum([0, 1, 0], V)).toEqual([4, 2]);
  });

  it("returns zeros for all-zero weights (a fully masked query)", () => {
    expect(weightedSum([0, 0, 0], V)).toEqual([0, 0]);
  });

  it("requires one weight per value row", () => {
    expect(problemOf(() => weightedSum([0.5, 0.5], V))).toBe("shape-mismatch");
    expect(problemOf(() => weightedSum([], V))).toBe("empty-vector");
  });
});

describe("valueContributions", () => {
  it("lists wⱼ·vⱼ for each key, and their sum is the output", () => {
    const weights = [0.5, 0.25, 0.25];
    const contributions = valueContributions(weights, V);
    expect(contributions).toEqual([
      [0, 1.5],
      [1, 0.5],
      [0.5, 0.75],
    ]);
    const total = [0, 1].map((c) => contributions.reduce((s, row) => s + (row[c] ?? 0), 0));
    expect(total).toEqual(weightedSum(weights, V));
  });
});

describe("aggregateValues", () => {
  it("is O = A·V, row by row, with shape [n_q, d_v]", () => {
    const random = seededRandom(9);
    const a = randomMatrix(random, 4, 3);
    const out = aggregateValues(a, V);
    expect(out).toEqual(matrixMultiply(a, V));
    expect(out).toHaveLength(4);
    expect(out.every((row) => row.length === 2)).toBe(true);
  });

  it("rejects weights that do not match the number of values", () => {
    expect(problemOf(() => aggregateValues([[0.5, 0.5]], V))).toBe("shape-mismatch");
  });
});
