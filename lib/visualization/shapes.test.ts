import { describe, expect, it } from "vitest";
import { MAX_GRID_LINES, angleArc, arrow, axes, gridLines, tesseract } from "./shapes";

const length = (v: readonly number[]) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));

function expectVector(actual: readonly number[] | undefined, expected: readonly number[], tolerance = 1e-12) {
  expect(actual).toBeDefined();
  expect(actual).toHaveLength(expected.length);
  actual?.forEach((value, i) => expect(Math.abs(value - (expected[i] ?? Number.NaN))).toBeLessThan(tolerance));
}

describe("axes", () => {
  it("draws one line per axis through the origin", () => {
    expect(axes(3, 5)).toEqual([
      { axis: "x", from: [-5, 0, 0], to: [5, 0, 0] },
      { axis: "y", from: [0, -5, 0], to: [0, 5, 0] },
      { axis: "z", from: [0, 0, -5], to: [0, 0, 5] },
    ]);
    const four = axes(4, 2);
    expect(four.map((line) => line.axis)).toEqual(["x", "y", "z", "w"]);
    expect(four[3]).toEqual({ axis: "w", from: [0, 0, 0, -2], to: [0, 0, 0, 2] });
  });

  it("rejects invalid arguments", () => {
    expect(() => axes(5, 1)).toThrow(RangeError);
    expect(() => axes(3, 0)).toThrow(RangeError);
    expect(() => axes(3, Number.NaN)).toThrow(RangeError);
  });
});

describe("gridLines", () => {
  it("draws lines every step in the chosen plane, skipping 0 where the axes are", () => {
    const lines = gridLines("xz", 2, 1);
    expect(lines).toHaveLength(8); // at −2, −1, 1, 2, in both directions
    for (const line of lines) {
      expect(line.from[1]).toBe(0); // all in the xz plane
      expect(line.to[1]).toBe(0);
      const fixed = line.from[0] === line.to[0] ? line.from[0] : line.from[2];
      expect(fixed).not.toBe(0);
    }
    expect(lines).toContainEqual({ from: [1, 0, -2], to: [1, 0, 2] });
    expect(lines).toContainEqual({ from: [-2, 0, -1], to: [2, 0, -1] });
  });

  it("works with fractional steps and in 4D (w = 0)", () => {
    expect(gridLines("xy", 2, 0.5)).toHaveLength(16);
    for (const line of gridLines("yz", 1, 1, 4)) expect(line.from).toHaveLength(4);
  });

  it("refuses grids too large to draw and invalid steps", () => {
    expect(() => gridLines("xy", MAX_GRID_LINES, 1)).toThrow(RangeError);
    expect(() => gridLines("xy", 2, 0)).toThrow(RangeError);
    expect(() => gridLines("xy", 2, -1)).toThrow(RangeError);
    expect(() => gridLines("xz", 2, 1, 2)).toThrow(RangeError); // no z in 2D
  });
});

describe("arrow", () => {
  it("gives the unit direction", () => {
    const a = arrow([0, 0], [3, 4]);
    expect(a.from).toEqual([0, 0]);
    expect(a.to).toEqual([3, 4]);
    expectVector(a.direction ?? [], [0.6, 0.8]); // [3, 4] / 5
    expect(arrow([1, 1, 1], [1, 1, 1]).direction).toBeNull();
  });

  it("copies its inputs and validates them", () => {
    const from = [0, 0, 0];
    expect(arrow(from, [1, 0, 0]).from).not.toBe(from);
    expect(() => arrow([0, 0], [1, 0, 0])).toThrow(RangeError);
    expect(() => arrow([0, 0], [Number.NaN, 0])).toThrow(RangeError);
  });
});

describe("angleArc", () => {
  it("sweeps from a towards b at the given radius", () => {
    const arc = angleArc([1, 0, 0], [0, 5, 0], 2, 2);
    expect(arc).toHaveLength(3);
    expectVector(arc[0], [2, 0, 0]);
    expectVector(arc[1], [Math.SQRT2, Math.SQRT2, 0]); // 45°, radius 2
    expectVector(arc[2], [0, 2, 0]);
  });

  it("keeps every point on the circle and in the plane of a and b, in 4D", () => {
    const arc = angleArc([1, 0, 0, 1], [0, 1, 0, 1], 3);
    expect(arc).toHaveLength(25);
    for (const p of arc) {
      expect(length(p)).toBeCloseTo(3, 12);
      expect(p[2]).toBeCloseTo(0, 12); // a and b both have z = 0
    }
    // Ends point along b: b / ‖b‖ × 3 = [0, 3/√2, 0, 3/√2].
    expectVector(arc[24], [0, 3 / Math.SQRT2, 0, 3 / Math.SQRT2]);
  });

  it("works in 2D", () => {
    expectVector(angleArc([1, 0], [-1, 1], 1, 1)[1], [-Math.SQRT1_2, Math.SQRT1_2]);
  });

  it("is empty for zero vectors and for the same direction", () => {
    expect(angleArc([0, 0, 0], [1, 0, 0], 1)).toEqual([]);
    expect(angleArc([1, 2, 3], [2, 4, 6], 1)).toEqual([]);
  });

  it("draws a half circle for opposite vectors, in a deterministic plane", () => {
    const arc = angleArc([1, 0, 0], [-3, 0, 0], 1, 2);
    expectVector(arc[0], [1, 0, 0]);
    expectVector(arc[1], [0, 1, 0]); // the first axis not parallel to a is y
    expectVector(arc[2], [-1, 0, 0]);
  });

  it("rejects invalid arguments", () => {
    expect(() => angleArc([1, 0], [0, 1, 0], 1)).toThrow(RangeError);
    expect(() => angleArc([1, 0], [Number.NaN, 1], 1)).toThrow(RangeError);
    expect(() => angleArc([1, 0], [0, 1], 0)).toThrow(RangeError);
    expect(() => angleArc([1, 0], [0, 1], 1, 0)).toThrow(RangeError);
  });
});

describe("tesseract", () => {
  const { vertices, edges } = tesseract();

  it("has 16 distinct vertices with every coordinate ±1", () => {
    expect(vertices).toHaveLength(16);
    const keys = vertices.map((v) => v.join(",")).sort();
    expect(keys.filter((key, i) => key === keys[i - 1])).toEqual([]);
    for (const v of vertices) {
      expect(v).toHaveLength(4);
      for (const x of v) expect(Math.abs(x)).toBe(1);
    }
  });

  it("has 32 distinct edges, each joining vertices that differ in exactly one coordinate", () => {
    expect(edges).toHaveLength(32);
    const keys = edges.map(([a, b]) => `${a}-${b}`).sort();
    expect(keys.filter((key, i) => key === keys[i - 1])).toEqual([]);
    for (const [a, b] of edges) {
      const va = vertices[a]!;
      const vb = vertices[b]!;
      expect(va.filter((x, k) => x !== vb[k])).toHaveLength(1);
      expect(length(va.map((x, k) => x - vb[k]!))).toBe(2); // edge length 2 × halfSize
    }
  });

  it("gives every vertex exactly 4 edges", () => {
    for (let i = 0; i < 16; i++) expect(edges.filter(([a, b]) => a === i || b === i)).toHaveLength(4);
  });

  it("scales with halfSize and rejects invalid sizes", () => {
    expect(tesseract(3).vertices[15]).toEqual([3, 3, 3, 3]);
    expect(tesseract(3).vertices[0]).toEqual([-3, -3, -3, -3]);
    expect(() => tesseract(0)).toThrow(RangeError);
  });
});
