import { describe, expect, it } from "vitest";
import { EXAMPLE_POSITIONS } from "../../content/embeddings/example-data";
import { compareMethods, isShiftInvariant } from "./compare";

const a = [1, 0, 0, 1];
const b = [0, 1, 1, 0];
const byMethod = (shift: number, i = 0, j = 1) => {
  const { results } = compareMethods(a, b, i, j, shift, EXAMPLE_POSITIONS);
  return { learned: results[0], sinusoidal: results[1], rope: results[2] };
};

describe("compareMethods", () => {
  it("adds the learned rows: (a + P[0]) · (b + P[1]) = 0.105", () => {
    // a + P[0] = [1.05, 0, 0.1, 0.95]; b + P[1] = [0, 1.1, 1.05, 0].
    expect(byMethod(1).learned?.score).toBeCloseTo(0.105, 12);
  });

  it("adds sinusoids: (a + PE(0)) · (b + PE(1)) by hand", () => {
    const pe1 = [Math.sin(1), Math.cos(1), Math.sin(0.01), Math.cos(0.01)];
    const first = [1, 1, 0, 2]; // a + PE(0) = a + [0, 1, 0, 1]
    const second = b.map((v, k) => v + (pe1[k] ?? 0));
    expect(byMethod(1).sinusoidal?.score).toBeCloseTo(first.reduce((s, v, k) => s + v * (second[k] ?? 0), 0), 12);
  });

  it("rotates for RoPE: R(0)a · R(1)b = −sin 1 + sin 0.01", () => {
    expect(byMethod(1).rope?.score).toBeCloseTo(-Math.sin(1) + Math.sin(0.01), 12);
  });

  it("keeps only RoPE's score unchanged when both positions move together", () => {
    const r = byMethod(2);
    expect(r.rope && isShiftInvariant(r.rope)).toBe(true);
    expect(r.sinusoidal && isShiftInvariant(r.sinusoidal)).toBe(false);
    expect(r.learned && isShiftInvariant(r.learned)).toBe(false);
  });

  it("reports the learned table's length limit instead of a score", () => {
    const shiftedPast = byMethod(4); // positions 4 and 5: the 5-row table has no row 5
    expect(shiftedPast.learned?.score).not.toBeNull();
    expect(shiftedPast.learned?.shiftedScore).toBeNull();
    expect(shiftedPast.learned?.problem).toMatch(/Position 5 has no learned vector/);
    expect(shiftedPast.learned && isShiftInvariant(shiftedPast.learned)).toBeNull();
    const outside = byMethod(0, 0, 6);
    expect(outside.learned?.score).toBeNull();
    expect(outside.rope?.score).not.toBeNull();
  });

  it("reports the offset and rejects invalid input", () => {
    expect(compareMethods(a, b, 2, 5, 0, EXAMPLE_POSITIONS).offset).toBe(3);
    expect(() => compareMethods(a, [1, 2], 0, 1, 0, EXAMPLE_POSITIONS)).toThrow();
    expect(() => compareMethods(a, b, -1, 1, 0, EXAMPLE_POSITIONS)).toThrow();
    expect(() => compareMethods(a, b, 0, 1, 1.5, EXAMPLE_POSITIONS)).toThrow();
  });
});
