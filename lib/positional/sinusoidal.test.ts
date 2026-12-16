import { describe, expect, it } from "vitest";
import { dot } from "../embeddings/vector-math";
import { PositionalError } from "./errors";
import {
  angularFrequency,
  createPositionalEncodingMatrix,
  createSinusoidalEncoding,
  dimensionRole,
  getPositionVector,
  pairCount,
  describeSinusoidalValue,
  shiftEncoding,
  sinusoidalValue,
  wavelength,
} from "./sinusoidal";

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

describe("frequencies and wavelengths", () => {
  it("uses ωᵢ = 10000^(−2i/d)", () => {
    // d = 8: 10000^(−2i/8) = 10^(−i) → 1, 0.1, 0.01, 0.001.
    expect(angularFrequency(0, 8)).toBe(1);
    expect(angularFrequency(1, 8)).toBeCloseTo(0.1, 12);
    expect(angularFrequency(2, 8)).toBeCloseTo(0.01, 12);
    expect(angularFrequency(3, 8)).toBeCloseTo(0.001, 12);
  });

  it("gives wavelengths 2π · 10000^(2i/d), from 2π up to below 10000 · 2π", () => {
    expect(wavelength(0, 8)).toBeCloseTo(2 * Math.PI, 12);
    expect(wavelength(1, 4)).toBeCloseTo(200 * Math.PI, 9); // 2π · 10000^(1/2) = 2π · 100
    const longest = wavelength(255, 512);
    expect(longest).toBeLessThan(10_000 * 2 * Math.PI);
    expect(longest).toBeGreaterThan(9_000 * 2 * Math.PI);
  });

  it("supports another base", () => {
    expect(angularFrequency(1, 4, 100)).toBeCloseTo(0.1, 12); // 100^(−2/4)
  });

  it("counts pairs, including an unpaired last sine", () => {
    expect(pairCount(8)).toBe(4);
    expect(pairCount(5)).toBe(3);
  });

  it("assigns sine to even dimensions and cosine to odd ones", () => {
    expect(dimensionRole(0, 8)).toEqual({ pair: 0, fn: "sin" });
    expect(dimensionRole(5, 8)).toEqual({ pair: 2, fn: "cos" });
  });
});

describe("encoding vectors", () => {
  it("starts at [0, 1, 0, 1, …] for position 0", () => {
    expect(createSinusoidalEncoding(0, 6)).toEqual([0, 1, 0, 1, 0, 1]);
  });

  it("matches PE(1) and PE(2) for d = 4 by hand", () => {
    // ω₀ = 1, ω₁ = 10000^(−1/2) = 0.01.
    close(createSinusoidalEncoding(1, 4), [Math.sin(1), Math.cos(1), Math.sin(0.01), Math.cos(0.01)]);
    close(createSinusoidalEncoding(2, 4), [0.9092974268, -0.4161468365, 0.0199986667, 0.9998000067], 9);
  });

  it("handles an odd dimension with a trailing sine", () => {
    // d = 3: ω₀ = 1, ω₁ = 10000^(−2/3).
    close(createSinusoidalEncoding(1, 3), [Math.sin(1), Math.cos(1), Math.sin(10_000 ** (-2 / 3))]);
  });

  it("reads single values with sinusoidalValue", () => {
    expect(sinusoidalValue(3, 0, 8)).toBeCloseTo(Math.sin(3), 12);
    expect(sinusoidalValue(3, 3, 8)).toBeCloseTo(Math.cos(0.3), 12);
  });

  it("builds a table with one row per position", () => {
    const table = createPositionalEncodingMatrix(5, 4);
    expect(table).toHaveLength(5);
    close(table[2] ?? [], createSinusoidalEncoding(2, 4));
    close(getPositionVector(table, 4), createSinusoidalEncoding(4, 4));
  });

  it("keeps every value between −1 and 1", () => {
    for (const row of createPositionalEncodingMatrix(64, 16)) for (const v of row) expect(Math.abs(v)).toBeLessThanOrEqual(1);
  });
});

describe("relative-offset properties", () => {
  it("reaches PE(pos + k) by a fixed rotation of PE(pos)", () => {
    close(shiftEncoding(createSinusoidalEncoding(3, 8), 4), createSinusoidalEncoding(7, 8));
    close(shiftEncoding(createSinusoidalEncoding(10, 8), 4), createSinusoidalEncoding(14, 8));
    close(shiftEncoding(createSinusoidalEncoding(9, 8), -5), createSinusoidalEncoding(4, 8));
  });

  it("gives PE(p) · PE(q) = Σᵢ cos(ωᵢ(p − q)), which depends only on p − q", () => {
    const expected = [1, 0.1, 0.01, 0.001].reduce((sum, w) => sum + Math.cos(5 * w), 0);
    expect(dot(createSinusoidalEncoding(0, 8), createSinusoidalEncoding(5, 8))).toBeCloseTo(expected, 12);
    expect(dot(createSinusoidalEncoding(10, 8), createSinusoidalEncoding(15, 8))).toBeCloseTo(expected, 12);
  });
});

describe("describeSinusoidalValue", () => {
  it("shows the working for PE(3, 3) with d = 8: cos(3 / 10000^(2/8)) = cos(0.3)", () => {
    const w = describeSinusoidalValue(3, 3, 8);
    expect(w).toMatchObject({ pair: 1, fn: "cos" });
    expect(w.exponent).toBe(0.25);
    expect(w.divisor).toBeCloseTo(10, 10);
    expect(w.angle).toBeCloseTo(0.3, 12);
    expect(w.value).toBeCloseTo(Math.cos(0.3), 12);
    expect(w.wavelength).toBeCloseTo(20 * Math.PI, 9);
  });
});

describe("validation", () => {
  it("rejects invalid dimensions, positions, bases and lengths", () => {
    expect(problem(() => createSinusoidalEncoding(0, 0))).toBe("invalid-dimension");
    expect(problem(() => createSinusoidalEncoding(0, 2.5))).toBe("invalid-dimension");
    expect(problem(() => createSinusoidalEncoding(-1, 4))).toBe("invalid-position");
    expect(problem(() => createSinusoidalEncoding(0.5, 4))).toBe("invalid-position");
    expect(problem(() => createSinusoidalEncoding(1, 4, 1))).toBe("invalid-base");
    expect(problem(() => createSinusoidalEncoding(1, 4, Number.NaN))).toBe("invalid-base");
    expect(problem(() => angularFrequency(4, 8))).toBe("invalid-dimension");
    expect(problem(() => dimensionRole(8, 8))).toBe("invalid-dimension");
    expect(problem(() => createPositionalEncodingMatrix(0, 4))).toBe("invalid-position");
    expect(problem(() => createPositionalEncodingMatrix(4097, 4))).toBe("too-long");
  });

  it("refuses positions outside a table", () => {
    expect(problem(() => getPositionVector(createPositionalEncodingMatrix(3, 4), 3))).toBe("too-long");
  });

  it("refuses to shift an odd-dimensional or non-finite encoding", () => {
    expect(problem(() => shiftEncoding([0, 1, 0], 1))).toBe("odd-dimension");
    expect(problem(() => shiftEncoding([0, Number.POSITIVE_INFINITY], 1))).toBe("non-finite");
    expect(problem(() => shiftEncoding([], 1))).toBe("empty-vector");
    expect(problem(() => shiftEncoding([0, 1], 0.5))).toBe("invalid-position");
  });
});

describe("sinusoidal encoding properties", () => {
  it("keeps every value in [−1, 1] and every complete pair on the unit circle", () => {
    for (const d of [2, 4, 7, 16, 512]) {
      for (const position of [0, 1, 7, 100, 4095]) {
        const pe = createSinusoidalEncoding(position, d);
        expect(pe).toHaveLength(d);
        expect(pe.every((value) => value >= -1 && value <= 1)).toBe(true);
        for (let pair = 0; pair < Math.floor(d / 2); pair += 1) {
          const s = pe[2 * pair] ?? 0;
          const c = pe[2 * pair + 1] ?? 0;
          expect(s * s + c * c).toBeCloseTo(1, 12);
        }
      }
    }
  });

  it("starts every position-0 vector as [0, 1, 0, 1, …], with a trailing 0 for odd d", () => {
    expect(createSinusoidalEncoding(0, 6)).toEqual([0, 1, 0, 1, 0, 1]);
    expect(createSinusoidalEncoding(0, 5)).toEqual([0, 1, 0, 1, 0]);
  });

  it("gives an odd d a final sine with no cosine partner", () => {
    // d = 3: pair 1 has ω = 10000^(−2/3), and only its sine fits.
    const pe = createSinusoidalEncoding(1, 3);
    expect(pe).toHaveLength(3);
    expect(pe[2]).toBeCloseTo(Math.sin(10000 ** (-2 / 3)), 15);
    expect(createSinusoidalEncoding(2, 1)).toEqual([Math.sin(2)]);
  });

  it("slows down from pair to pair: each frequency is below the previous one", () => {
    const d = 64;
    const frequencies = Array.from({ length: d / 2 }, (_, pair) => angularFrequency(pair, d));
    expect(frequencies[0]).toBe(1);
    expect(frequencies.every((f, i) => i === 0 || f < (frequencies[i - 1] ?? 0))).toBe(true);
  });

  it("refuses dimensions above MAX_DIMENSION (16,384)", () => {
    expect(() => createSinusoidalEncoding(0, 16_385)).toThrow(PositionalError);
    expect(createSinusoidalEncoding(0, 16_384)).toHaveLength(16_384);
  });
});
