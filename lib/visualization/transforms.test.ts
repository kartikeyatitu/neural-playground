import { describe, expect, it } from "vitest";
import { apply, axisRotation, compose, degreesToRadians, identity, multiply, radiansToDegrees, rotate, rotationMatrix, transpose } from "./transforms";
import { PLANES_3D, PLANES_4D } from "./types";

/** Tolerance for values that should be mathematically exact. */
const EPS = 1e-12;
const HALF_PI = Math.PI / 2;

function expectVector(actual: readonly number[], expected: readonly number[], tolerance = EPS) {
  expect(actual).toHaveLength(expected.length);
  actual.forEach((value, i) => expect(Math.abs(value - (expected[i] ?? Number.NaN)), `component ${i}`).toBeLessThan(tolerance));
}

// Independent helpers for checking invariants (not the code under test).
const length = (v: readonly number[]) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
const dotOf = (a: readonly number[], b: readonly number[]) => a.reduce((s, x, i) => s + x * (b[i] ?? 0), 0);

describe("rotationMatrix", () => {
  it("turns the first axis of each plane onto the second by 90°", () => {
    expectVector(rotate([1, 0, 0], "xy", HALF_PI), [0, 1, 0]);
    expectVector(rotate([1, 0, 0], "xz", HALF_PI), [0, 0, 1]);
    expectVector(rotate([0, 1, 0], "yz", HALF_PI), [0, 0, 1]);
    expectVector(rotate([1, 0, 0, 0], "xw", HALF_PI), [0, 0, 0, 1]);
    expectVector(rotate([0, 1, 0, 0], "yw", HALF_PI), [0, 0, 0, 1]);
    expectVector(rotate([0, 0, 1, 0], "zw", HALF_PI), [0, 0, 0, 1]);
  });

  it("matches hand-worked values", () => {
    // [3, 4] turned 90° anticlockwise is [−4, 3].
    expectVector(rotate([3, 4, 0], "xy", HALF_PI), [-4, 3, 0]);
    // 45° in xy: [1, 0] → [√½, √½].
    expectVector(rotate([1, 0, 0], "xy", Math.PI / 4), [Math.SQRT1_2, Math.SQRT1_2, 0]);
    // 30° in xw: [1, 0, 0, 0] → [cos 30°, 0, 0, sin 30°] = [√3/2, 0, 0, 1/2].
    expectVector(rotate([1, 0, 0, 0], "xw", Math.PI / 6), [Math.sqrt(3) / 2, 0, 0, 0.5]);
  });

  it("leaves coordinates outside the plane unchanged", () => {
    const r = rotate([1, 2, 3, 4], "xw", 1.234);
    expect(r[1]).toBe(2);
    expect(r[2]).toBe(3);
  });

  it("handles boundary angles: 0, π, −π, 2π", () => {
    const v = [1, -2, 3];
    expectVector(rotate(v, "xy", 0), v);
    expectVector(rotate(v, "xy", Math.PI), [-1, 2, 3]);
    expectVector(rotate(v, "xy", -Math.PI), [-1, 2, 3]);
    expectVector(rotate(v, "xy", 2 * Math.PI), v);
  });

  it("undoes itself with the opposite angle", () => {
    const v = [0.3, -1.7, 2.2, -0.4];
    for (const plane of PLANES_4D) expectVector(rotate(rotate(v, plane, 0.7), plane, -0.7), v);
  });

  it("is orthonormal: M · Mᵀ = I", () => {
    for (const plane of PLANES_4D) {
      const m = rotationMatrix(4, plane, 0.913);
      const transpose = m.map((row, r) => row.map((_, c) => m[c]![r]!));
      multiply(m, transpose).forEach((row, r) => expectVector(row, identity(4)[r]!));
    }
  });

  it("rejects invalid arguments", () => {
    expect(() => rotationMatrix(3, "xw", 1)).toThrow(RangeError);
    expect(() => rotationMatrix(4, "xy", Number.NaN)).toThrow(RangeError);
    expect(() => rotationMatrix(4, "xy", Number.POSITIVE_INFINITY)).toThrow(RangeError);
    // @ts-expect-error: 2D is not a supported rotation space
    expect(() => identity(2)).toThrow(RangeError);
    expect(() => rotate([1, 0], "xy", 1)).toThrow(RangeError);
    expect(() => apply(identity(3), [1, 2])).toThrow(RangeError);
    expect(() => apply(identity(3), [1, Number.NaN, 2])).toThrow(RangeError);
    expect(() => multiply(identity(3), identity(4))).toThrow(RangeError);
  });

  it("never changes its input", () => {
    const v = Object.freeze([1, 2, 3, 4]);
    const result = rotate(v, "zw", 0.5);
    expect(v).toEqual([1, 2, 3, 4]);
    expect(result).not.toBe(v);
  });
});

describe("rotations preserve geometry", () => {
  const a3 = [1, -2, 3];
  const b3 = [-4, 0.5, 2];
  const a4 = [1, -2, 3, 0.5];
  const b4 = [-4, 0.5, 2, -1];
  // Worked by hand: ‖a3‖² = 1 + 4 + 9 = 14; a3 · b3 = −4 − 1 + 6 = 1.
  // ‖a4‖² = 14 + 0.25 = 14.25; a4 · b4 = 1 − 0.5 = 0.5.
  const angles = [0, 0.1, HALF_PI, 2, Math.PI, -2.5, 7];

  it("keeps 3D lengths and dot products in every plane and angle", () => {
    for (const plane of PLANES_3D) {
      for (const angle of angles) {
        const ra = rotate(a3, plane, angle);
        const rb = rotate(b3, plane, angle);
        expect(length(ra)).toBeCloseTo(Math.sqrt(14), 12);
        expect(dotOf(ra, rb)).toBeCloseTo(1, 12);
      }
    }
  });

  it("keeps 4D lengths and dot products, so angles are unchanged", () => {
    for (const plane of PLANES_4D) {
      for (const angle of angles) {
        const ra = rotate(a4, plane, angle);
        const rb = rotate(b4, plane, angle);
        expect(length(ra)).toBeCloseTo(Math.sqrt(14.25), 12);
        expect(dotOf(ra, rb)).toBeCloseTo(0.5, 12);
        const cos = dotOf(ra, rb) / (length(ra) * length(rb));
        expect(cos).toBeCloseTo(0.5 / (Math.sqrt(14.25) * Math.sqrt(21.25)), 12);
      }
    }
  });

  it("stays stable over many consecutive rotations", () => {
    let v = [...a4];
    for (let k = 0; k < 1000; k++) v = rotate(v, PLANES_4D[k % 6]!, 0.37);
    expect(length(v)).toBeCloseTo(Math.sqrt(14.25), 9);
  });
});

describe("compose", () => {
  it("adds angles in the same plane: 30° then 60° is 90°", () => {
    expectVector(apply(compose(3, [{ plane: "xy", angle: Math.PI / 6 }, { plane: "xy", angle: Math.PI / 3 }]), [1, 0, 0]), [0, 1, 0]);
  });

  it("applies rotations in the order given, and order matters", () => {
    const xyThenXz = compose(3, [{ plane: "xy", angle: HALF_PI }, { plane: "xz", angle: HALF_PI }]);
    const xzThenXy = compose(3, [{ plane: "xz", angle: HALF_PI }, { plane: "xy", angle: HALF_PI }]);
    // xy first: [1,0,0] → [0,1,0]; then xz leaves y alone → [0,1,0].
    expectVector(apply(xyThenXz, [1, 0, 0]), [0, 1, 0]);
    // xz first: [1,0,0] → [0,0,1]; then xy leaves z alone → [0,0,1].
    expectVector(apply(xzThenXy, [1, 0, 0]), [0, 0, 1]);
  });

  it("gives the identity for no rotations", () => {
    expect(compose(4, [])).toEqual(identity(4));
  });

  it("converts degrees and radians", () => {
    expect(degreesToRadians(180)).toBeCloseTo(Math.PI, 15);
    expect(radiansToDegrees(HALF_PI)).toBeCloseTo(90, 12);
  });
});

describe("transpose and axis rotations", () => {
  it("transposes, and a rotation's transpose undoes it", () => {
    expect(transpose([[1, 2, 3], [4, 5, 6]])).toEqual([[1, 4], [2, 5], [3, 6]]);
    const r = rotationMatrix(4, "yw", 0.8);
    multiply(r, transpose(r)).forEach((row, i) => expectVector(row, identity(4)[i]!));
    expect(() => transpose([[1, 2], [3]])).toThrow(RangeError);
  });

  it("follows the right-hand rule about each axis (90°)", () => {
    // About x: y → z, z → −y.
    expectVector(apply(axisRotation("x", HALF_PI), [0, 1, 0]), [0, 0, 1]);
    expectVector(apply(axisRotation("x", HALF_PI), [0, 0, 1]), [0, -1, 0]);
    // About y: z → x, x → −z.
    expectVector(apply(axisRotation("y", HALF_PI), [0, 0, 1]), [1, 0, 0]);
    expectVector(apply(axisRotation("y", HALF_PI), [1, 0, 0]), [0, 0, -1]);
    // About z: x → y.
    expectVector(apply(axisRotation("z", HALF_PI), [1, 0, 0]), [0, 1, 0]);
  });

  it("leaves the axis itself unchanged and keeps lengths", () => {
    expectVector(apply(axisRotation("y", 1.1), [0, 3, 0]), [0, 3, 0]);
    expect(length(apply(axisRotation("x", 2.3), [1, -2, 3]))).toBeCloseTo(Math.sqrt(14), 12);
  });
});
