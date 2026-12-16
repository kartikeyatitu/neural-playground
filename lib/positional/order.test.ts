import { describe, expect, it } from "vitest";
import { addPositions } from "../embeddings/positional";
import { compareOrders, permuteRows, simpleSelfAttention } from "./order";

const X = [
  [1, 0, 0.5],
  [0, 1, -0.5],
  [0.5, 0.5, 1],
];

const closeRows = (a: readonly (readonly number[])[], b: readonly (readonly number[])[]) => {
  expect(a).toHaveLength(b.length);
  a.forEach((row, i) => row.forEach((value, k) => expect(value).toBeCloseTo(b[i]?.[k] ?? NaN, 12)));
};

describe("simpleSelfAttention", () => {
  it("computes softmax(X·Xᵀ/√d)·X by hand for two orthogonal tokens", () => {
    // Scores: [[1/√2, 0], [0, 1/√2]]; softmax row 0 = [e^(1/√2), 1] / (e^(1/√2) + 1).
    const { weights, outputs } = simpleSelfAttention([
      [1, 0],
      [0, 1],
    ]);
    const a = Math.exp(1 / Math.SQRT2) / (Math.exp(1 / Math.SQRT2) + 1);
    closeRows(weights, [
      [a, 1 - a],
      [1 - a, a],
    ]);
    closeRows(outputs, [
      [a, 1 - a],
      [1 - a, a],
    ]);
  });

  it("gives attention weights that sum to 1 per position", () => {
    for (const row of simpleSelfAttention(X).weights) expect(row.reduce((s, w) => s + w, 0)).toBeCloseTo(1, 12);
  });

  it("is permutation-equivariant: reordering the input reorders the output identically", () => {
    const order = [2, 0, 1];
    closeRows(simpleSelfAttention(permuteRows(X, order)).outputs, permuteRows(simpleSelfAttention(X).outputs, order));
  });

  it("stops being equivariant once position vectors are added", () => {
    const P = [
      [0.3, 0, 0],
      [0, 0.3, 0],
      [0, 0, 0.3],
    ];
    const order = [2, 0, 1];
    const reorderedThenPositioned = simpleSelfAttention(addPositions(permuteRows(X, order), P)).outputs;
    const positionedThenReordered = permuteRows(simpleSelfAttention(addPositions(X, P)).outputs, order);
    expect(reorderedThenPositioned[0]?.[0]).not.toBeCloseTo(positionedThenReordered[0]?.[0] ?? NaN, 6);
  });

  it("rejects empty, ragged and non-finite input", () => {
    expect(() => simpleSelfAttention([])).toThrow();
    expect(() => simpleSelfAttention([[1, 2], [1]])).toThrow();
    expect(() => simpleSelfAttention([[Number.NaN]])).toThrow();
  });
});

describe("permuteRows", () => {
  it("reorders rows and rejects orders that repeat or skip a position", () => {
    expect(permuteRows(["a", "b", "c"], [2, 0, 1])).toEqual(["c", "a", "b"]);
    expect(() => permuteRows(["a", "b"], [0, 0])).toThrow();
    expect(() => permuteRows(["a", "b"], [0])).toThrow();
  });
});

describe("compareOrders", () => {
  const P = [
    [0, 1, 0],
    [0.84, 0.54, 0.01],
    [0.91, -0.42, 0.02],
  ];

  it("lines each token up with its new position in the reordered sequence", () => {
    const result = compareOrders(X, [2, 1, 0], P);
    expect(result.rows.map((r) => [r.positionA, r.positionB])).toEqual([[0, 2], [1, 1], [2, 0]]);
  });

  it("finds identical outputs without positions and different ones with them", () => {
    const result = compareOrders(X, [2, 1, 0], P);
    expect(result.plainDifference).toBeLessThan(1e-12);
    expect(result.positionedDifference).toBeGreaterThan(0.01);
    // The middle token stays at position 1 in both orders, but its neighbours moved, so it differs too.
    expect(result.rows[1]?.plainDifference).toBeLessThan(1e-12);
    expect(result.rows[1]?.positionedDifference).toBeGreaterThan(0);
  });

  it("finds no difference at all when the order is unchanged", () => {
    const result = compareOrders(X, [0, 1, 2], P);
    expect(result.plainDifference).toBe(0);
    expect(result.positionedDifference).toBe(0);
  });

  it("needs a position vector for every token", () => {
    expect(() => compareOrders(X, [0, 1, 2], P.slice(0, 2))).toThrow();
  });
});
