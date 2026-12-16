import { describe, expect, it } from "vitest";
import { NEGATIVE_RGB, NEUTRAL_RGB, POSITIVE_RGB, divergingColor, labelIndices, linearScale, polylinePath } from "./charts";

const rgb = (values: readonly number[]) => `rgb(${values.join(", ")})`;

describe("linearScale", () => {
  it("maps the domain onto the range, including reversed ranges", () => {
    const scale = linearScale([-1, 1], [100, 0]);
    expect(scale(-1)).toBe(100);
    expect(scale(0)).toBe(50);
    expect(scale(1)).toBe(0);
  });

  it("maps a zero-width domain to the midpoint", () => {
    expect(linearScale([2, 2], [0, 10])(2)).toBe(5);
  });
});

describe("divergingColor", () => {
  it("is neutral at 0 and reaches each end colour at the range limits", () => {
    expect(divergingColor(0, [-1, 1])).toBe(rgb(NEUTRAL_RGB));
    expect(divergingColor(1, [-1, 1])).toBe(rgb(POSITIVE_RGB));
    expect(divergingColor(-1, [-1, 1])).toBe(rgb(NEGATIVE_RGB));
  });

  it("clamps values beyond the range", () => {
    expect(divergingColor(5, [-1, 1])).toBe(rgb(POSITIVE_RGB));
    expect(divergingColor(-5, [-1, 1])).toBe(rgb(NEGATIVE_RGB));
  });

  it("mixes halfway for half the range", () => {
    const half = NEUTRAL_RGB.map((c, i) => Math.round(c + ((POSITIVE_RGB[i] ?? 0) - c) * 0.5));
    expect(divergingColor(0.5, [-1, 1])).toBe(rgb(half));
  });
});

describe("polylinePath", () => {
  it("moves to the first point and draws lines to the rest", () => {
    expect(polylinePath([0, 10, 20], [5, 0, 5.555])).toBe("M 0 5 L 10 0 L 20 5.56");
  });
});

describe("labelIndices", () => {
  it("labels everything when there is room", () => {
    expect(labelIndices(4, 6)).toEqual([0, 1, 2, 3]);
  });

  it("spaces labels evenly and always includes the last index", () => {
    expect(labelIndices(50, 6)).toEqual([0, 10, 20, 30, 40, 49]);
    expect(labelIndices(32, 5)).toEqual([0, 8, 16, 24, 31]);
  });

  it("drops a regular label that would crowd the last one", () => {
    // step 5: 0, 5, …, 30, then 31 is only 1 away from 30, so 30 is dropped.
    expect(labelIndices(32, 8)).toEqual([0, 5, 10, 15, 20, 25, 31]);
  });

  it("returns nothing for an empty axis", () => {
    expect(labelIndices(0, 5)).toEqual([]);
  });
});
