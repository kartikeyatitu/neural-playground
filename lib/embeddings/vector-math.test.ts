import { describe, expect, it } from "vitest";
import {
  add,
  angleDegrees,
  cosine,
  distance,
  dot,
  formatNumber,
  formatVector,
  lookupRows,
  norm,
  normalize,
  oneHot,
  scale,
  softmax,
  subtract,
  vectorTimesMatrix,
} from "./vector-math";

describe("vector math", () => {
  it("computes dot products, lengths and distances", () => {
    expect(dot([1, 3], [3, 1])).toBe(6);
    expect(norm([3, 4])).toBe(5);
    expect(distance([1, 1], [4, 5])).toBe(5);
    expect(add([1, 2], [3, 4])).toEqual([4, 6]);
    expect(subtract([1, 2], [3, 4])).toEqual([-2, -2]);
    expect(scale([1, -2], 2)).toEqual([2, -4]);
  });

  it("rejects vectors of different lengths", () => {
    expect(() => dot([1, 2], [1])).toThrow(RangeError);
  });

  it("computes cosine similarity and angles", () => {
    expect(cosine([1, 3], [3, 1])).toBeCloseTo(0.6, 12);
    expect(angleDegrees([1, 3], [3, 1])).toBeCloseTo(53.1301, 3);
    expect(cosine([1, 0], [0, 1])).toBe(0);
    expect(cosine([1, 2], [-1, -2])).toBeCloseTo(-1, 12);
    // Scaling a vector never changes its direction.
    expect(cosine([1, 3], scale([3, 1], 2))).toBeCloseTo(cosine([1, 3], [3, 1]), 12);
    expect(angleDegrees([2, 2], [1, 1])).toBeCloseTo(0, 4);
  });

  it("refuses cosine similarity for a zero vector", () => {
    expect(() => cosine([0, 0], [1, 2])).toThrow(RangeError);
  });

  it("treats a one-hot vector times a matrix as a row lookup", () => {
    const table = [
      [0.1, 0.2],
      [0.3, 0.4],
      [0.5, 0.6],
    ];
    expect(oneHot(1, 3)).toEqual([0, 1, 0]);
    expect(vectorTimesMatrix(oneHot(2, 3), table)).toEqual([0.5, 0.6]);
    expect(lookupRows(table, [2, 0, 2])).toEqual([table[2], table[0], table[2]]);
    expect(() => oneHot(3, 3)).toThrow(RangeError);
    expect(() => lookupRows(table, [3])).toThrow(RangeError);
  });

  it("computes a stable softmax", () => {
    const p = softmax([0.5, -0.2]);
    expect(p[0]).toBeCloseTo(1 / (1 + Math.exp(-0.7)), 12);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(softmax([1000, 1000])).toEqual([0.5, 0.5]);
  });

  it("formats numbers with a true minus sign and no negative zero", () => {
    expect(formatNumber(-0.26)).toBe("−0.26");
    expect(formatNumber(-0.001)).toBe("0.00");
    expect(formatNumber(0.97866, 3)).toBe("0.979");
    expect(formatVector([0.5, -0.2])).toBe("[0.50, −0.20]");
  });
});

describe("normalize", () => {
  it("returns the unit vector in the same direction", () => {
    expect(normalize([3, 4])).toEqual([0.6, 0.8]);
    expect(norm(normalize([1, -2, 2]))).toBeCloseTo(1, 12);
    expect(() => normalize([0, 0])).toThrow(RangeError);
  });
});
