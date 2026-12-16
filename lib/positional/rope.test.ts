import { describe, expect, it } from "vitest";
import { norm } from "../embeddings/vector-math";
import {
  applyRoPE,
  applyRoPEToQueryKey,
  calculateAttentionScore,
  ropeAngles,
  ropeAttentionScore,
  ropeFrequencies,
  ropePairs,
  ropeShiftCheck,
  ropeWorking,
  rotateVectorPair,
  scoresMatch,
  toSplitHalfLayout,
} from "./rope";

const close = (actual: readonly number[], expected: readonly number[], digits = 10) => {
  expect(actual).toHaveLength(expected.length);
  actual.forEach((value, i) => expect(value).toBeCloseTo(expected[i] ?? NaN, digits));
};
const problem = (fn: () => unknown) => {
  try {
    fn();
  } catch (error) {
    return (error as { problem?: string }).problem;
  }
  return "no error";
};

describe("rotateVectorPair", () => {
  it("turns (1, 0) a quarter and a half turn anticlockwise", () => {
    close(rotateVectorPair(1, 0, Math.PI / 2), [0, 1]);
    close(rotateVectorPair(1, 0, Math.PI), [-1, 0]);
    close(rotateVectorPair(0, 1, Math.PI / 2), [-1, 0]);
  });

  it("follows [x cos θ − y sin θ, x sin θ + y cos θ]", () => {
    close(rotateVectorPair(2, 1, 0.5), [2 * Math.cos(0.5) - Math.sin(0.5), 2 * Math.sin(0.5) + Math.cos(0.5)]);
  });

  it("keeps the length of the pair", () => {
    const [x, y] = rotateVectorPair(3, 4, 1.234);
    expect(Math.hypot(x, y)).toBeCloseTo(5, 12);
  });
});

describe("rotation properties (Implement lesson 6)", () => {
  const point = [0.8, -1.3] as const;

  it("undoes a rotation by θ with a rotation by −θ", () => {
    const [x, y] = rotateVectorPair(point[0], point[1], 0.7);
    close(rotateVectorPair(x, y, -0.7), [...point], 12);
  });

  it("composes: rotating by a and then by b is rotating by a + b", () => {
    const [x, y] = rotateVectorPair(point[0], point[1], 0.4);
    close(rotateVectorPair(x, y, 1.1), rotateVectorPair(point[0], point[1], 1.5), 12);
  });

  it("returns to the start after a full turn of 2π", () => {
    close(rotateVectorPair(point[0], point[1], 2 * Math.PI), [...point], 12);
  });

  it("turns clockwise for a negative angle", () => {
    close(rotateVectorPair(1, 0, -Math.PI / 2), [0, -1]);
  });

  it("keeps the dot product of two vectors turned by the same angle", () => {
    const a = rotateVectorPair(1, 2, 0.9);
    const b = rotateVectorPair(-0.5, 0.25, 0.9);
    expect(a[0] * b[0] + a[1] * b[1]).toBeCloseTo(1 * -0.5 + 2 * 0.25, 12);
  });

  it("makes the dot product depend only on the difference of two angles", () => {
    const score = (alpha: number, beta: number) => {
      const a = rotateVectorPair(1, 2, alpha);
      const b = rotateVectorPair(-0.5, 0.25, beta);
      return a[0] * b[0] + a[1] * b[1];
    };
    expect(score(0.3, 1.0)).toBeCloseTo(score(2.3, 3.0), 12);
    expect(Math.abs(score(0.3, 1.0) - score(0.3, 2.0))).toBeGreaterThan(0.1);
  });

  it("refuses non-finite input", () => {
    expect(problem(() => rotateVectorPair(1, 0, Number.NaN))).toBe("non-finite");
    expect(problem(() => rotateVectorPair(Number.POSITIVE_INFINITY, 0, 1))).toBe("non-finite");
  });
});

describe("frequencies, angles and pairs", () => {
  it("uses θᵢ = 10000^(−2i/d)", () => {
    close(ropeFrequencies(4), [1, 0.01], 12);
    close(ropeFrequencies(8), [1, 0.1, 0.01, 0.001], 12);
    close(ropeFrequencies(2), [1], 12);
  });

  it("multiplies each frequency by the position", () => {
    close(ropeAngles(3, 8), [3, 0.3, 0.03, 0.003], 12);
    close(ropeAngles(0, 8), [0, 0, 0, 0]);
  });

  it("pairs neighbours (interleaved) or halves (split-half)", () => {
    expect(ropePairs(6, "interleaved")).toEqual([[0, 1], [2, 3], [4, 5]]);
    expect(ropePairs(6, "split-half")).toEqual([[0, 3], [1, 4], [2, 5]]);
  });
});

describe("applyRoPE", () => {
  it("rotates each interleaved pair by m·θᵢ", () => {
    close(applyRoPE([1, 0, 1, 0], 1), [Math.cos(1), Math.sin(1), Math.cos(0.01), Math.sin(0.01)]);
    close(applyRoPE([0, 1, 2, 0], 2), [-Math.sin(2), Math.cos(2), 2 * Math.cos(0.02), 2 * Math.sin(0.02)]);
  });

  it("rotates split-half pairs (i, i + d/2)", () => {
    close(applyRoPE([1, 1, 0, 0], 1, { pairing: "split-half" }), [Math.cos(1), Math.cos(0.01), Math.sin(1), Math.sin(0.01)]);
  });

  it("leaves position 0 unchanged", () => {
    close(applyRoPE([0.3, -1, 2, 0.5], 0), [0.3, -1, 2, 0.5]);
  });

  it("never changes a vector's length", () => {
    const v = [0.3, -1, 2, 0.5, 1, 1];
    expect(norm(applyRoPE(v, 17))).toBeCloseTo(norm(v), 12);
  });

  it("gives the same result in either layout, once coordinates are reordered", () => {
    const v = [0.3, -1, 2, 0.5, 1, -2];
    close(toSplitHalfLayout(applyRoPE(v, 7)), applyRoPE(toSplitHalfLayout(v), 7, { pairing: "split-half" }));
  });

  it("reorders interleaved coordinates into split-half order", () => {
    expect(toSplitHalfLayout([0, 1, 2, 3, 4, 5])).toEqual([0, 2, 4, 1, 3, 5]);
  });
});

describe("attention scores", () => {
  it("computes q · k, optionally divided by √d", () => {
    expect(calculateAttentionScore([1, 2], [3, 4])).toBe(11);
    expect(calculateAttentionScore([1, 2], [3, 4], { scaled: true })).toBeCloseTo(11 / Math.SQRT2, 12);
  });

  it("gives cos(3) for q = k = [1, 0] three positions apart (d = 2, θ = 1)", () => {
    expect(ropeAttentionScore([1, 0], [1, 0], 0, 3)).toBeCloseTo(Math.cos(3), 12);
    expect(ropeAttentionScore([1, 0], [1, 0], 4, 7)).toBeCloseTo(Math.cos(3), 12);
  });

  it("depends only on n − m: shifting both positions leaves the score unchanged", () => {
    const q = [1, 2, 3, 4, -1, 0.5];
    const k = [0.5, -1, 2, 0, 1, 1];
    const base = ropeAttentionScore(q, k, 2, 5);
    for (const shift of [1, 10, 100, 1000]) expect(ropeAttentionScore(q, k, 2 + shift, 5 + shift)).toBeCloseTo(base, 9);
    expect(ropeAttentionScore(q, k, 2, 6)).not.toBeCloseTo(base, 3);
  });

  it("equals the unrotated score when both positions are the same", () => {
    const q = [1, 2, 3, 4];
    const k = [0.5, -1, 2, 0];
    expect(ropeAttentionScore(q, k, 9, 9)).toBeCloseTo(calculateAttentionScore(q, k), 12);
  });

  it("rotates query and key for their own positions", () => {
    const { query, key } = applyRoPEToQueryKey([1, 0], [1, 0], 1, 2);
    close(query, [Math.cos(1), Math.sin(1)]);
    close(key, [Math.cos(2), Math.sin(2)]);
  });
});

describe("ropeWorking", () => {
  it("breaks the score into per-pair contributions that add up", () => {
    // q = [1, 0, 1, 0] at m = 1, k = [1, 0, 0, 1] at n = 2, θ = [1, 0.01].
    // Pair 0: cos(1)cos(2) + sin(1)sin(2) = cos(1). Pair 1: −cos(0.01)sin(0.02) + sin(0.01)cos(0.02) = −sin(0.01).
    const w = ropeWorking([1, 0, 1, 0], [1, 0, 0, 1], 1, 2);
    expect(w.pairs).toHaveLength(2);
    expect(w.pairs[0]?.contribution).toBeCloseTo(Math.cos(1), 12);
    expect(w.pairs[1]?.contribution).toBeCloseTo(-Math.sin(0.01), 12);
    expect(w.score).toBeCloseTo(Math.cos(1) - Math.sin(0.01), 12);
    expect(w.plainScore).toBe(1);
    expect(w.offset).toBe(1);
    expect(w.pairs[0]?.queryAngle).toBe(1);
    expect(w.pairs[0]?.keyAngle).toBe(2);
    close(w.pairs[0]?.queryAfter ?? [], [Math.cos(1), Math.sin(1)]);
  });

  it("names each pair's coordinates under the chosen layout", () => {
    expect(ropeWorking([1, 0, 0, 1], [1, 0, 0, 1], 0, 0, { pairing: "split-half" }).pairs.map((p) => p.indices)).toEqual([[0, 2], [1, 3]]);
  });
});

describe("ropeShiftCheck", () => {
  const q = [1, 0.5, 0.2, -0.4];
  const k = [0.8, 0.6, -0.3, 0.5];

  it("finds the same score when both positions move by the same amount", () => {
    for (const [m, n, shift] of [[0, 1, 3], [0, 1, 500], [2, 5, 97], [0, 2, 4000]] as const) {
      const check = ropeShiftCheck(q, k, m, n, shift);
      expect(check.offset).toBe(n - m);
      expect(check.matches, `${m}, ${n}, +${shift}`).toBe(true);
      expect(check.difference).toBeLessThan(1e-12);
    }
  });

  it("needs a tolerance: rounding makes some shifted scores differ in the last bits", () => {
    const check = ropeShiftCheck(q, k, 0, 1, 500);
    expect(check.score === check.shiftedScore).toBe(false);
    expect(check.matches).toBe(true);
  });

  it("needs a relative tolerance for large scores", () => {
    const check = ropeShiftCheck([3000, -1200, 2500, 4000], [-2200, 3100, 1800, 2700], 0, 1, 500);
    expect(check.difference).toBeGreaterThan(1e-9);
    expect(check.matches).toBe(true);
  });

  it("is a shift of both positions: moving only one changes the score", () => {
    const both = ropeShiftCheck(q, k, 0, 1, 5);
    const keyOnly = ropeAttentionScore(q, k, 0, 1 + 5);
    expect(scoresMatch(both.score, keyOnly)).toBe(false);
  });

  it("applies the same scaling to both scores", () => {
    const scaled = ropeShiftCheck(q, k, 1, 4, 10, { scaled: true });
    expect(scaled.score).toBeCloseTo(ropeShiftCheck(q, k, 1, 4, 10).score / 2, 12);
    expect(scaled.matches).toBe(true);
  });

  it("refuses a negative or fractional shift", () => {
    expect(problem(() => ropeShiftCheck(q, k, 0, 1, -1))).toBe("invalid-position");
    expect(problem(() => ropeShiftCheck(q, k, 0, 1, 0.5))).toBe("invalid-position");
  });
});

describe("scoresMatch", () => {
  it("treats rounding-level differences as equal and real ones as different", () => {
    expect(scoresMatch(0.1 + 0.2, 0.3)).toBe(true);
    expect(scoresMatch(1000, 1000 + 1e-8)).toBe(true);
    expect(scoresMatch(0.1663, 0.1664)).toBe(false);
  });
});

describe("validation", () => {
  it("rejects odd, empty, non-finite and mismatched vectors", () => {
    expect(problem(() => applyRoPE([1, 2, 3], 1))).toBe("odd-dimension");
    expect(problem(() => applyRoPE([], 1))).toBe("empty-vector");
    expect(problem(() => applyRoPE([1, Number.NaN], 1))).toBe("non-finite");
    expect(problem(() => applyRoPEToQueryKey([1, 2], [1, 2, 3, 4], 0, 0))).toBe("length-mismatch");
    expect(problem(() => calculateAttentionScore([1, 2], [1]))).toBe("length-mismatch");
    expect(problem(() => rotateVectorPair(1, 0, Number.POSITIVE_INFINITY))).toBe("non-finite");
  });

  it("rejects invalid positions and bases", () => {
    expect(problem(() => applyRoPE([1, 0], -1))).toBe("invalid-position");
    expect(problem(() => applyRoPE([1, 0], 1.5))).toBe("invalid-position");
    expect(problem(() => applyRoPE([1, 0], 1, { base: 0.5 }))).toBe("invalid-base");
    expect(problem(() => ropeFrequencies(0))).toBe("invalid-dimension");
  });
});
