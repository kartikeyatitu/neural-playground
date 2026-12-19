import { describe, expect, it } from "vitest";
import { EXAMPLE_WEIGHTS, EXAMPLE_X } from "../../content/self-attention/example-data";
import { dot } from "../embeddings/vector-math";
import { createQueryKeyValue } from "./projection";
import { calculateAttentionScores, defaultAttentionScale, multiplyScores, scaleAttentionScores } from "./scores";
import { problemOf, randomMatrix, seededRandom } from "./test-support";

const { query, key } = createQueryKeyValue(EXAMPLE_X, EXAMPLE_WEIGHTS);

describe("calculateAttentionScores", () => {
  it("reproduces the hand-calculated scores S = QKᵀ", () => {
    // S[0][1] = [1,1,1,1]·[2,0,2,0] = 4;  S[1][0] = [−2,0,2,0]·[−1,−1,1,1] = 2+2 = 4;  S[2][2] = [0,0,2,1]·[1,−1,2,1] = 5.
    expect(calculateAttentionScores(query, key)).toEqual([
      [0, 4, 3],
      [4, 0, 2],
      [3, 4, 5],
    ]);
  });

  it("puts the dot product of query i and key j at [i][j]", () => {
    const random = seededRandom(4);
    const q = randomMatrix(random, 3, 4);
    const k = randomMatrix(random, 5, 4);
    const scores = calculateAttentionScores(q, k);
    expect(scores).toHaveLength(3);
    scores.forEach((row, i) => {
      expect(row).toHaveLength(5);
      row.forEach((score, j) => expect(score).toBeCloseTo(dot(q[i] ?? [], k[j] ?? []), 12));
    });
  });

  it("is symmetric when queries and keys are the same rows", () => {
    const random = seededRandom(5);
    const q = randomMatrix(random, 4, 3);
    const scores = calculateAttentionScores(q, q);
    scores.forEach((row, i) => row.forEach((score, j) => expect(score).toBe(scores[j]?.[i])));
  });

  it("gives one score for a single token", () => {
    expect(calculateAttentionScores([[3, 4]], [[1, 2]])).toEqual([[11]]);
  });

  it("rejects queries and keys of different widths", () => {
    expect(problemOf(() => calculateAttentionScores([[1, 2]], [[1, 2, 3]]))).toBe("shape-mismatch");
  });
});

describe("scaling", () => {
  it("uses 1/√d_k as the default multiplier", () => {
    expect(defaultAttentionScale(4)).toBe(0.5);
    expect(defaultAttentionScale(64)).toBe(0.125);
    expect(defaultAttentionScale(2)).toBeCloseTo(Math.SQRT1_2, 15);
  });

  it("divides the worked example's scores by √4 = 2", () => {
    expect(scaleAttentionScores([[0, 4, 3]], 4)).toEqual([[0, 2, 1.5]]);
  });

  it("gives bit-for-bit the same result as multiplying by an explicit 1/√d_k", () => {
    const random = seededRandom(6);
    const scores = randomMatrix(random, 4, 4, 10);
    for (const dK of [1, 2, 3, 5, 7, 64, 100]) {
      expect(scaleAttentionScores(scores, dK)).toEqual(multiplyScores(scores, 1 / Math.sqrt(dK)));
    }
  });

  it("rejects an invalid multiplier or key dimension", () => {
    expect(problemOf(() => multiplyScores([[1]], 0))).toBe("invalid-scale");
    expect(problemOf(() => multiplyScores([[1]], -1))).toBe("invalid-scale");
    expect(problemOf(() => multiplyScores([[1]], Number.NaN))).toBe("invalid-scale");
    expect(problemOf(() => multiplyScores([[1]], Infinity))).toBe("invalid-scale");
    expect(problemOf(() => defaultAttentionScale(0))).toBe("invalid-dimension");
    expect(problemOf(() => defaultAttentionScale(2.5))).toBe("invalid-dimension");
  });

  it("rejects scaling that overflows", () => {
    expect(problemOf(() => multiplyScores([[1e300]], 1e10))).toBe("non-finite");
  });

  it("keeps the spread of scores of random vectors steady as d_k grows (why √d_k)", () => {
    // For q, k with independent components of mean 0 and variance 1, q·k has variance d_k.
    // Dividing by √d_k brings the spread back to about 1, whatever d_k is.
    const random = seededRandom(7);
    const gaussian = () => {
      const u = Math.max(random(), 1e-12);
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
    };
    const spread = (dK: number, scaled: boolean) => {
      const values = Array.from({ length: 4000 }, () => {
        const q = Array.from({ length: dK }, gaussian);
        const k = Array.from({ length: dK }, gaussian);
        return scaled ? dot(q, k) / Math.sqrt(dK) : dot(q, k);
      });
      const mean = values.reduce((s, v) => s + v, 0) / values.length;
      return Math.sqrt(values.reduce((s, v) => s + (v - mean) ** 2, 0) / values.length);
    };
    expect(spread(64, false)).toBeGreaterThan(6); // ≈ √64 = 8
    expect(spread(64, true)).toBeGreaterThan(0.85);
    expect(spread(64, true)).toBeLessThan(1.15);
    expect(spread(4, true)).toBeGreaterThan(0.85);
    expect(spread(4, true)).toBeLessThan(1.15);
  });
});
