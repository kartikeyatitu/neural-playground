import { describe, expect, it } from "vitest";
import { DEFAULT_FRAME, angleArc, gridValues, shortenEnd, tipLabel, toScreen, unitLength } from "./plot-geometry";

const frame = DEFAULT_FRAME; // 360 × 360, padding 26, range −5…5

describe("frame mapping", () => {
  it("uses one scale for both axes and puts the origin in the centre", () => {
    expect(unitLength(frame)).toBeCloseTo(30.8, 9);
    expect(toScreen(frame, 0, 0)).toEqual({ x: 180, y: 180 });
  });

  it("flips y so positive values go up", () => {
    const up = toScreen(frame, 0, 1);
    const right = toScreen(frame, 1, 0);
    expect(up.y).toBeLessThan(180);
    expect(right.x).toBeGreaterThan(180);
    expect(180 - up.y).toBeCloseTo(right.x - 180, 9); // equal scale, so angles are true
  });

  it("maps the range corners to the padded edges", () => {
    expect(toScreen(frame, -5, -5)).toEqual({ x: 26, y: 334 });
    expect(toScreen(frame, 5, 5)).toEqual({ x: 334, y: 26 });
  });

  it("lists the whole-number grid values", () => {
    expect(gridValues(frame)).toEqual([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]);
  });
});

describe("shortenEnd", () => {
  it("pulls the end back along the segment", () => {
    expect(shortenEnd({ x: 0, y: 0 }, { x: 10, y: 0 }, 3)).toEqual({ x: 7, y: 0 });
    const p = shortenEnd({ x: 0, y: 0 }, { x: 3, y: 4 }, 5);
    expect(p).toEqual({ x: 0, y: 0 });
  });

  it("never overshoots a short segment", () => {
    expect(shortenEnd({ x: 1, y: 1 }, { x: 2, y: 1 }, 5)).toEqual({ x: 1, y: 1 });
  });
});

describe("angleArc", () => {
  it("is null for zero vectors and identical directions", () => {
    expect(angleArc(frame, { x: 0, y: 0 }, { x: 1, y: 1 }, 40)).toBeNull();
    expect(angleArc(frame, { x: 1, y: 2 }, { x: 2, y: 4 }, 40)).toBeNull();
  });

  it("sweeps the short way round, in either order", () => {
    // From A = [1, 3] (71.6°) to B = [3, 1] (18.4°): clockwise, sweep-flag 1.
    const ab = angleArc(frame, { x: 1, y: 3 }, { x: 3, y: 1 }, 40);
    const ba = angleArc(frame, { x: 3, y: 1 }, { x: 1, y: 3 }, 40);
    expect(ab?.path).toMatch(/ 0 0 1 /);
    expect(ba?.path).toMatch(/ 0 0 0 /);
    // The label sits on the bisector (45°) in both cases.
    expect(ab?.label.x).toBeCloseTo(ba?.label.x ?? 0, 9);
    expect(ab?.label.x).toBeCloseTo(180 + 54 * Math.cos(Math.PI / 4), 9);
  });

  it("crosses the ±180° line the short way", () => {
    // 170° to −170° is 20° apart, not 340°.
    const toRad = (deg: number) => (deg * Math.PI) / 180;
    const arc = angleArc(frame, { x: Math.cos(toRad(170)), y: Math.sin(toRad(170)) }, { x: Math.cos(toRad(-170)), y: Math.sin(toRad(-170)) }, 40);
    // Label at 180°: directly left of the origin.
    expect(arc?.label.x).toBeCloseTo(180 - 54, 6);
    expect(arc?.label.y).toBeCloseTo(180, 6);
  });

  it("draws exactly opposite vectors as a half circle", () => {
    const arc = angleArc(frame, { x: 2, y: 1 }, { x: -2, y: -1 }, 40);
    expect(arc).not.toBeNull();
    expect(arc?.path).toMatch(/A 40 40 0 0 0 /);
  });
});

describe("tipLabel", () => {
  it("places the label beyond the tip, along the vector", () => {
    const label = tipLabel(frame, { x: 3, y: 0 });
    expect(label.x).toBeCloseTo(toScreen(frame, 3, 0).x + 14, 9);
    expect(label.y).toBeCloseTo(180, 9);
  });

  it("stays inside the frame at the edges", () => {
    for (const tip of [{ x: 5, y: 5 }, { x: -5, y: -5 }, { x: 5, y: -5 }, { x: -5, y: 5 }]) {
      const label = tipLabel(frame, tip);
      expect(label.x).toBeGreaterThanOrEqual(10);
      expect(label.x).toBeLessThanOrEqual(350);
      expect(label.y).toBeGreaterThanOrEqual(14);
      expect(label.y).toBeLessThanOrEqual(350);
    }
  });

  it("handles a zero vector", () => {
    expect(tipLabel(frame, { x: 0, y: 0 })).toEqual({ x: 194, y: 166 });
  });
});
