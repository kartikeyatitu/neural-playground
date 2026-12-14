import { describe, expect, it } from "vitest";
import { EXAMPLE_EMBEDDINGS } from "../../content/embeddings/example-data";
import { SIMILARITY_PRESETS } from "../../content/experiments/embeddings/similarity-presets";
import {
  analyseVectors,
  canScale,
  formatCompact,
  formatTerm,
  magnitude,
  projectOnto,
  scalarProjection,
  validatePair,
  type VectorAnalysis,
} from "./similarity";
import { cosine, dot, norm, scale } from "./vector-math";

function valid(analysis: VectorAnalysis) {
  if (!analysis.ok) throw new Error(`Expected a valid analysis, got ${analysis.reason}`);
  return analysis;
}

describe("validatePair", () => {
  it("reports empty, mismatched and non-finite input", () => {
    expect(validatePair([], [])).toBe("empty");
    expect(validatePair([1], [])).toBe("empty");
    expect(validatePair([1, 2], [1, 2, 3])).toBe("dimension-mismatch");
    expect(validatePair([1, Number.NaN], [1, 2])).toBe("non-finite");
    expect(validatePair([1, 2], [Number.POSITIVE_INFINITY, 2])).toBe("non-finite");
    expect(validatePair([1, 2], [3, 4])).toBeNull();
  });
});

describe("analyseVectors", () => {
  it("never throws for invalid input; it returns the reason", () => {
    expect(analyseVectors([], [])).toEqual({ ok: false, reason: "empty" });
    expect(analyseVectors([1, 2], [1])).toEqual({ ok: false, reason: "dimension-mismatch" });
    expect(analyseVectors([Number.NaN, 1], [1, 1])).toEqual({ ok: false, reason: "non-finite" });
  });

  it("shows every step for A = [1, 3], B = [3, 1]", () => {
    const result = valid(analyseVectors([1, 3], [3, 1]));
    expect(result.dot.terms).toEqual([
      { a: 1, b: 3, product: 3 },
      { a: 3, b: 1, product: 3 },
    ]);
    expect(result.dot.sum).toBe(6);
    expect(result.magnitudeA).toEqual({ squares: [1, 9], sumOfSquares: 10, value: Math.sqrt(10) });
    if (!result.cosine.defined) throw new Error("cosine should be defined");
    expect(result.cosine.value).toBeCloseTo(0.6, 12);
    // arccos(0.6) = 53.130102…°
    expect(result.cosine.degrees).toBeCloseTo(53.1301, 4);
    expect(result.cosine.relation).toBe("acute");
  });

  it("keeps its steps consistent with vector-math", () => {
    const a = [0.8, 0.1, -0.4, 0.3];
    const b = [0.05, -0.1, 0.6, 0.2];
    const result = valid(analyseVectors(a, b));
    expect(result.dot.terms.reduce((sum, term) => sum + term.product, 0)).toBeCloseTo(dot(a, b), 12);
    expect(Math.sqrt(result.magnitudeA.sumOfSquares)).toBeCloseTo(norm(a), 12);
    if (!result.cosine.defined) throw new Error("cosine should be defined");
    expect(result.cosine.value).toBeCloseTo(cosine(a, b), 12);
  });

  it("returns an explicitly undefined cosine for zero vectors, never NaN", () => {
    const oneZero = valid(analyseVectors([1, 3], [0, 0]));
    expect(oneZero.cosine).toEqual({ defined: false, reason: "zero-vector", zeroVectors: ["b"] });
    expect(oneZero.dot.sum).toBe(0);
    const bothZero = valid(analyseVectors([0, 0], [0, 0]));
    expect(bothZero.cosine).toEqual({ defined: false, reason: "zero-vector", zeroVectors: ["a", "b"] });
  });

  it("snaps floating-point noise to exact 0°, 90° and 180°", () => {
    // Raw arithmetic gives cos = 0.9999999999999999 and θ ≈ 8.5e−7° here.
    const same = valid(analyseVectors([1, 2], [3, 6]));
    expect(same.cosine).toEqual({ defined: true, value: 1, degrees: 0, relation: "same-direction" });
    const opposite = valid(analyseVectors([0.1, 0.7], [-0.3, -2.1]));
    expect(opposite.cosine).toEqual({ defined: true, value: -1, degrees: 180, relation: "opposite" });
    const perpendicular = valid(analyseVectors([0.1, 0.3], [0.3, -0.1]));
    expect(perpendicular.cosine).toEqual({ defined: true, value: 0, degrees: 90, relation: "perpendicular" });
  });

  it("works in any dimension, like real embeddings", () => {
    const result = valid(analyseVectors([1, 0, 0, 0, 0], [0, 0, 0, 0, 2]));
    expect(result.dot.terms).toHaveLength(5);
    if (!result.cosine.defined) throw new Error("cosine should be defined");
    expect(result.cosine.relation).toBe("perpendicular");
  });
});

describe("scaling", () => {
  it("changes the dot product but not the cosine for positive factors; negation flips the sign", () => {
    const a = [1, 3];
    const b = [3, 1];
    const base = valid(analyseVectors(a, b));
    const doubled = valid(analyseVectors(a, scale(b, 2)));
    const flipped = valid(analyseVectors(a, scale(b, -1)));
    expect(doubled.dot.sum).toBe(2 * base.dot.sum);
    if (!base.cosine.defined || !doubled.cosine.defined || !flipped.cosine.defined) throw new Error("defined");
    expect(doubled.cosine.value).toBeCloseTo(base.cosine.value, 12);
    expect(flipped.cosine.value).toBeCloseTo(-base.cosine.value, 12);
    expect(flipped.cosine.degrees).toBeCloseTo(180 - base.cosine.degrees, 9);
  });

  it("canScale keeps coordinates within the limit and readable", () => {
    expect(canScale([2, 4], 2, 5)).toBe(false); // 8 > 5
    expect(canScale([2, 2], 2, 5)).toBe(true);
    expect(canScale([2, -2.5], 2, 5)).toBe(true); // exactly 5 is allowed
    expect(canScale([0.015, 1], 0.5, 5)).toBe(false); // 0.0075 would display as 0.00
    expect(canScale([0, 1], 0.5, 5)).toBe(true); // zeros stay zero
    expect(canScale([1, 1], 0, 5)).toBe(false);
    expect(canScale([1, 1], Number.NaN, 5)).toBe(false);
  });
});

describe("projection", () => {
  it("projects a onto b", () => {
    // (a · b / ‖b‖²) b = (6 / 10)[3, 1] = [1.8, 0.6]
    const p = projectOnto([1, 3], [3, 1]) ?? [];
    expect(p[0]).toBeCloseTo(1.8, 12);
    expect(p[1]).toBeCloseTo(0.6, 12);
    expect(scalarProjection([1, 3], [3, 1])).toBeCloseTo(6 / Math.sqrt(10), 12);
    // Perpendicular vectors cast no shadow.
    const none = projectOnto([1, 3], [3, -1]) ?? [];
    expect(Math.abs(none[0] ?? 1)).toBe(0);
    expect(Math.abs(none[1] ?? 1)).toBe(0);
  });

  it("is null for a zero or invalid b", () => {
    expect(projectOnto([1, 3], [0, 0])).toBeNull();
    expect(scalarProjection([1, 3], [0, 0])).toBeNull();
    expect(projectOnto([1, 3], [1])).toBeNull();
  });
});

describe("magnitude", () => {
  it("is the Pythagorean length", () => {
    expect(magnitude([3, 4])).toEqual({ squares: [9, 16], sumOfSquares: 25, value: 5 });
    expect(magnitude([0, 0]).value).toBe(0);
  });
});

describe("formatting", () => {
  it("formats compact numbers and bracketed negative terms", () => {
    expect(formatCompact(3)).toBe("3");
    expect(formatCompact(-0.5)).toBe("−0.5");
    expect(formatCompact(3.16227766)).toBe("3.162");
    expect(formatCompact(-0.0001)).toBe("0");
    expect(formatTerm(-1)).toBe("(−1)");
    expect(formatTerm(2.5)).toBe("2.5");
    expect(formatTerm(-0.0001)).toBe("0");
  });
});

describe("similarity presets", () => {
  it("each produce exactly the result they claim", () => {
    for (const preset of SIMILARITY_PRESETS) {
      const result = valid(analyseVectors(preset.a, preset.b));
      const shown = result.cosine.defined ? result.cosine.relation : "undefined";
      expect(shown, preset.id).toBe(preset.shows);
      for (const value of [...preset.a, ...preset.b]) expect(Math.abs(value), preset.id).toBeLessThanOrEqual(5);
    }
  });

  it("match their hand-calculated values", () => {
    const expected: Record<string, { dot: number; cos: number | null; degrees: number | null }> = {
      start: { dot: 6, cos: 0.6, degrees: 53.1301 },
      same: { dot: 5, cos: 1, degrees: 0 },
      scaled: { dot: 10, cos: 1, degrees: 0 },
      similar: { dot: 11, cos: 11 / Math.sqrt(130), degrees: 15.2551 },
      perpendicular: { dot: 0, cos: 0, degrees: 90 },
      dissimilar: { dot: -8, cos: -0.8, degrees: 143.1301 },
      opposite: { dot: -5, cos: -1, degrees: 180 },
      zero: { dot: 0, cos: null, degrees: null },
    };
    for (const preset of SIMILARITY_PRESETS) {
      const result = valid(analyseVectors(preset.a, preset.b));
      const want = expected[preset.id];
      if (!want) throw new Error(`No expectation for ${preset.id}`);
      expect(result.dot.sum, preset.id).toBe(want.dot);
      if (want.cos === null) {
        expect(result.cosine.defined, preset.id).toBe(false);
      } else {
        if (!result.cosine.defined) throw new Error(`${preset.id}: cosine should be defined`);
        expect(result.cosine.value, preset.id).toBeCloseTo(want.cos, 9);
        expect(result.cosine.degrees, preset.id).toBeCloseTo(want.degrees ?? 0, 3);
      }
    }
  });

  it("show that dropping dimensions distorts cosine similarity (cat vs and)", () => {
    const cat = EXAMPLE_EMBEDDINGS[2] ?? [];
    const and = EXAMPLE_EMBEDDINGS[6] ?? [];
    const full = valid(analyseVectors(cat, and));
    const firstTwo = valid(analyseVectors(cat.slice(0, 2), and.slice(0, 2)));
    if (!full.cosine.defined || !firstTwo.cosine.defined) throw new Error("defined");
    expect(full.cosine.value.toFixed(3)).toBe("-0.246");
    expect(firstTwo.cosine.value.toFixed(3)).toBe("0.333");
  });
});
