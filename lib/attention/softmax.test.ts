import { describe, expect, it } from "vitest";
import { softmax, softmaxRows, softmaxWorking } from "./softmax";
import { problemOf, randomMatrix, seededRandom } from "./test-support";

const sum = (values: readonly number[]) => values.reduce((s, v) => s + v, 0);

describe("softmax", () => {
  it("matches a hand calculation: [0, 2, 1.5]", () => {
    // e⁰ = 1, e² ≈ 7.3891, e^1.5 ≈ 4.4817; total ≈ 12.8708 → 0.0777, 0.5741, 0.3482.
    const weights = softmax([0, 2, 1.5]);
    [0.0777, 0.5741, 0.3482].forEach((expected, i) => expect(weights[i]).toBeCloseTo(expected, 4));
  });

  it("gives weights that are positive and sum to 1", () => {
    const random = seededRandom(8);
    for (let t = 0; t < 50; t++) {
      const row = randomMatrix(random, 1, 1 + (t % 9), 20)[0] ?? [];
      const weights = softmax(row);
      expect(sum(weights)).toBeCloseTo(1, 12);
      expect(weights.every((w) => w > 0 && w <= 1)).toBe(true);
    }
  });

  it("is unchanged when the same number is added to every score", () => {
    const base = [0.3, -1.2, 2.5, 0];
    for (const shift of [-100, -3, 7, 1000]) {
      softmax(base.map((v) => v + shift)).forEach((w, i) => expect(w).toBeCloseTo(softmax(base)[i] ?? 0, 12));
    }
  });

  it("gives equal weights to equal scores", () => {
    expect(softmax([2, 2, 2, 2])).toEqual([0.25, 0.25, 0.25, 0.25]);
  });

  it("keeps the order of the scores", () => {
    const weights = softmax([1, 3, 2]);
    expect(weights[1]).toBeGreaterThan(weights[2] ?? 0);
    expect(weights[2]).toBeGreaterThan(weights[0] ?? 0);
  });

  it("gives a single score weight 1", () => {
    expect(softmax([-42])).toEqual([1]);
  });

  it("stays finite for very large positive and negative scores", () => {
    // exp(1000) overflows to Infinity; subtracting the maximum first avoids it.
    expect(Math.exp(1000)).toBe(Infinity);
    const large = softmax([1000, 999, 998]);
    expect(large.every(Number.isFinite)).toBe(true);
    expect(sum(large)).toBeCloseTo(1, 12);
    expect(large[0]).toBeCloseTo(1 / (1 + Math.exp(-1) + Math.exp(-2)), 12);
    const negative = softmax([-1000, -1001]);
    expect(negative[0]).toBeCloseTo(1 / (1 + Math.exp(-1)), 12);
  });

  it("gives −∞ (a masked entry) weight exactly 0", () => {
    const weights = softmax([1, -Infinity, 1]);
    expect(weights).toEqual([0.5, 0, 0.5]);
  });

  it("throws for a row where every entry is −∞ (0/0 is undefined)", () => {
    expect(problemOf(() => softmax([-Infinity, -Infinity]))).toBe("fully-masked");
  });

  it("rejects NaN, +∞ and an empty row", () => {
    expect(problemOf(() => softmax([1, Number.NaN]))).toBe("non-finite");
    expect(problemOf(() => softmax([1, Infinity]))).toBe("non-finite");
    expect(problemOf(() => softmax([]))).toBe("empty-vector");
  });
});

describe("softmaxWorking", () => {
  it("shows every intermediate step", () => {
    const working = softmaxWorking([1, 3, -Infinity]);
    expect(working.max).toBe(3);
    expect(working.shifted).toEqual([-2, 0, -Infinity]);
    expect(working.exponentials).toEqual([Math.exp(-2), 1, 0]);
    expect(working.total).toBe(Math.exp(-2) + 1);
    expect(working.weights).toEqual([Math.exp(-2) / (Math.exp(-2) + 1), 1 / (Math.exp(-2) + 1), 0]);
  });

  it("keeps every exponential in [0, 1] and the total at least 1", () => {
    const working = softmaxWorking([500, -20, 499.5, 0]);
    expect(working.exponentials.every((e) => e >= 0 && e <= 1)).toBe(true);
    expect(working.total).toBeGreaterThanOrEqual(1);
  });
});

describe("softmaxRows", () => {
  it("normalises each row on its own (over the keys)", () => {
    const rows = softmaxRows([
      [0, 0],
      [5, 5],
      [0, Math.log(3)],
    ]);
    expect(rows[0]).toEqual([0.5, 0.5]);
    expect(rows[1]).toEqual([0.5, 0.5]);
    expect(rows[2]?.[0]).toBeCloseTo(0.25, 12);
    expect(rows[2]?.[1]).toBeCloseTo(0.75, 12);
  });

  it("makes every row, not every column, sum to 1", () => {
    const rows = softmaxRows([
      [1, 2, 3],
      [3, 0, 0],
    ]);
    rows.forEach((row) => expect(sum(row)).toBeCloseTo(1, 12));
    expect(sum(rows.map((row) => row[0] ?? 0))).not.toBeCloseTo(1, 3);
  });

  it("throws for a fully masked row and for a ragged matrix", () => {
    expect(problemOf(() => softmaxRows([[1, 2], [-Infinity, -Infinity]]))).toBe("fully-masked");
    expect(problemOf(() => softmaxRows([[1, 2], [3]]))).toBe("ragged-matrix");
  });
});
