import { describe, expect, it } from "vitest";
import { DEFAULT_VIEWPORT, arrowheadPoints, depthOpacity, depthRange, svgScale, toSvg, type Viewport } from "./render";

const viewport: Viewport = { size: 200, extent: 5, padding: 0 }; // 20 SVG units per view unit

describe("toSvg", () => {
  it("puts the origin in the centre, scales evenly and flips y", () => {
    expect(svgScale(viewport)).toBe(20);
    expect(toSvg(viewport, { x: 0, y: 0 })).toEqual({ x: 100, y: 100 });
    expect(toSvg(viewport, { x: 5, y: 5 })).toEqual({ x: 200, y: 0 });
    expect(toSvg(viewport, { x: -2, y: -1 })).toEqual({ x: 60, y: 120 });
  });

  it("keeps the default viewport square and padded", () => {
    expect(svgScale(DEFAULT_VIEWPORT)).toBeCloseTo((200 - 12) / 6.5, 12);
  });
});

describe("arrowheadPoints", () => {
  it("draws a triangle with its tip at the target, pointing along the direction", () => {
    // Pointing right in view space: base 10 units to the left, ±4 vertically.
    expect(arrowheadPoints({ x: 100, y: 100 }, { x: 1, y: 0 }, 10, 4)).toBe("100,100 90,104 90,96");
    // Pointing up in view space means up on screen (smaller SVG y): base below the tip.
    expect(arrowheadPoints({ x: 50, y: 50 }, { x: 0, y: 1 }, 10, 4)).toBe("50,50 54,60 46,60");
  });
});

describe("depth cue", () => {
  const scene = (depths: number[]) => ({
    issues: [],
    items: depths.map((depth, i) => ({ kind: "point" as const, id: String(i), at: { x: 0, y: 0, depth }, depth, layer: 0 as const, tone: "muted" as const })),
  });

  it("fades far items and keeps near ones opaque", () => {
    const range = depthRange(scene([-2, 0, 2]));
    expect(range).toEqual({ min: -2, max: 2 });
    expect(depthOpacity(-2, range)).toBe(0.4);
    expect(depthOpacity(0, range)).toBe(0.7);
    expect(depthOpacity(2, range)).toBe(1);
  });

  it("is fully opaque for flat or empty scenes and invalid depths", () => {
    expect(depthRange(scene([]))).toEqual({ min: 0, max: 0 });
    expect(depthOpacity(3, { min: 1, max: 1 })).toBe(1);
    expect(depthOpacity(Number.NaN, { min: 0, max: 2 })).toBe(1);
  });
});
