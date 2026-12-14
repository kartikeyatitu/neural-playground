import { describe, expect, it } from "vitest";
import { analyseVectors } from "../embeddings/similarity";
import type { CameraState } from "./camera";
import { minimumViewerDistance, pictureAngleDegrees, planeView, project3to2, project4to3, type Projection4 } from "./projection";
import { tesseract } from "./shapes";
import { rotate } from "./transforms";
import { PLANES_4D, type Point3, type ScreenPoint } from "./types";

const PERSPECTIVE: Projection4 = { kind: "perspective", viewerDistance: 12, minDenominator: 0.5 };
const FRONT: CameraState = { yaw: 0, pitch: 0, zoom: 1 };

function point<T>(result: { ok: true; point: T } | { ok: false; reason: string }): T {
  if (!result.ok) throw new Error(`Projection failed: ${result.reason}`);
  return result.point;
}

describe("project4to3", () => {
  it("orthographic projection drops w, deterministically", () => {
    expect(point(project4to3([1, 2, 3, 4], { kind: "orthographic" }))).toEqual({ x: 1, y: 2, z: 3 });
    expect(project4to3([1, 2, 3, 4], { kind: "orthographic" })).toEqual(project4to3([1, 2, 3, 4], { kind: "orthographic" }));
    expect(point(project4to3([1, 2, 3, -9], { kind: "orthographic" }))).toEqual({ x: 1, y: 2, z: 3 });
  });

  it("perspective scales by D / (D − w)", () => {
    // w = 6, D = 12: factor 12 / 6 = 2.
    expect(point(project4to3([1, 2, 3, 6], PERSPECTIVE))).toEqual({ x: 2, y: 4, z: 6 });
    // w = 0: unchanged.
    expect(point(project4to3([1, 2, 3, 0], PERSPECTIVE))).toEqual({ x: 1, y: 2, z: 3 });
    // w = −12: factor 12 / 24 = 0.5 (further away, smaller).
    expect(point(project4to3([2, -4, 6, -12], PERSPECTIVE))).toEqual({ x: 1, y: -2, z: 3 });
  });

  it("rejects points at, behind or too close to the viewer", () => {
    expect(point(project4to3([1, 1, 1, 11.5], PERSPECTIVE))).toEqual({ x: 24, y: 24, z: 24 }); // D − w = 0.5, allowed
    expect(project4to3([1, 1, 1, 11.6], PERSPECTIVE)).toEqual({ ok: false, reason: "too-close" });
    expect(project4to3([1, 1, 1, 12], PERSPECTIVE)).toEqual({ ok: false, reason: "too-close" }); // division by zero
    expect(project4to3([1, 1, 1, 30], PERSPECTIVE)).toEqual({ ok: false, reason: "too-close" }); // behind the viewer
  });

  it("rejects invalid input and configuration without throwing", () => {
    expect(project4to3([1, 2, 3], PERSPECTIVE)).toEqual({ ok: false, reason: "invalid-input" });
    expect(project4to3([1, 2, 3, Number.NaN], PERSPECTIVE)).toEqual({ ok: false, reason: "invalid-input" });
    expect(project4to3([], { kind: "orthographic" })).toEqual({ ok: false, reason: "invalid-input" });
    for (const config of [
      { viewerDistance: 0, minDenominator: 0.5 },
      { viewerDistance: Number.NaN, minDenominator: 0.5 },
      { viewerDistance: 12, minDenominator: 0 },
      { viewerDistance: 12, minDenominator: Number.POSITIVE_INFINITY },
    ]) {
      expect(project4to3([1, 2, 3, 4], { kind: "perspective", ...config })).toEqual({ ok: false, reason: "invalid-config" });
    }
  });

  it("minimumViewerDistance projects every point within ±limit, after any rotation", () => {
    // Coordinates within ±5 → longest vector 2 × 5 = 10; with 2 to spare, D = 12.
    expect(minimumViewerDistance(5, 2)).toBe(12);
    const config: Projection4 = { kind: "perspective", viewerDistance: minimumViewerDistance(5, 2), minDenominator: 2 };
    for (const corner of tesseract(5).vertices) {
      for (const plane of PLANES_4D) {
        for (const angle of [0, 0.6, Math.PI / 4, 2.1, Math.PI]) {
          expect(project4to3(rotate(corner, plane, angle), config).ok).toBe(true);
        }
      }
    }
  });
});

describe("project3to2", () => {
  it("from the front, shows x and y with z as depth", () => {
    expect(point(project3to2([1, 2, 3], FRONT))).toEqual({ x: 1, y: 2, depth: 3 });
  });

  it("scales x and y by zoom but not depth", () => {
    expect(point(project3to2([1, -2, 3], { ...FRONT, zoom: 2 }))).toEqual({ x: 2, y: -4, depth: 3 });
  });

  it("applies yaw (xz plane) and pitch (yz plane)", () => {
    // Yaw 90°: x turns onto z, so [1, 0, 0] points straight at the viewer.
    const yawed = point(project3to2([1, 0, 0], { ...FRONT, yaw: Math.PI / 2 }));
    expect(yawed.x).toBeCloseTo(0, 12);
    expect(yawed.depth).toBeCloseTo(1, 12);
    // Pitch 90°: y turns onto z.
    const pitched = point(project3to2([0, 1, 0], { ...FRONT, pitch: Math.PI / 2 }));
    expect(pitched.y).toBeCloseTo(0, 12);
    expect(pitched.depth).toBeCloseTo(1, 12);
  });

  it("accepts a Point3 from a 4D projection", () => {
    expect(point(project3to2({ x: 1, y: 2, z: 3 }, FRONT))).toEqual({ x: 1, y: 2, depth: 3 });
  });

  it("supports perspective with a guarded denominator", () => {
    // Camera at d = 10; a point at z = 5 has factor 10 / (10 − 5) = 2.
    expect(point(project3to2([1, 1, 5], FRONT, { kind: "perspective", cameraDistance: 10, minDenominator: 0.5 }))).toEqual({ x: 2, y: 2, depth: 5 });
    expect(project3to2([1, 1, 10], FRONT, { kind: "perspective", cameraDistance: 10, minDenominator: 0.5 })).toEqual({ ok: false, reason: "too-close" });
    expect(project3to2([1, 1, 1], FRONT, { kind: "perspective", cameraDistance: -1, minDenominator: 0.5 })).toEqual({ ok: false, reason: "invalid-config" });
  });

  it("rejects invalid input and cameras", () => {
    expect(project3to2([1, 2], FRONT)).toEqual({ ok: false, reason: "invalid-input" });
    expect(project3to2([1, 2, Number.NaN], FRONT)).toEqual({ ok: false, reason: "invalid-input" });
    expect(project3to2({ x: 1, y: Number.POSITIVE_INFINITY, z: 0 }, FRONT)).toEqual({ ok: false, reason: "invalid-input" });
    expect(project3to2([1, 2, 3], { ...FRONT, zoom: 0 })).toEqual({ ok: false, reason: "invalid-config" });
    expect(project3to2([1, 2, 3], { ...FRONT, yaw: Number.NaN })).toEqual({ ok: false, reason: "invalid-config" });
  });
});

describe("planeView", () => {
  it("selects the right coordinates, with the left-out one as depth", () => {
    expect(point(planeView([1, 2, 3], "xy"))).toEqual({ x: 1, y: 2, depth: 3 });
    expect(point(planeView([1, 2, 3], "xz"))).toEqual({ x: 1, y: 3, depth: 2 });
    expect(point(planeView([1, 2, 3], "yz"))).toEqual({ x: 2, y: 3, depth: 1 });
    expect(point(planeView({ x: -1, y: -2, z: -3 }, "yz"))).toEqual({ x: -2, y: -3, depth: -1 });
  });

  it("rejects invalid input", () => {
    expect(planeView([1, 2, 3, 4], "xy")).toEqual({ ok: false, reason: "invalid-input" });
    expect(planeView([Number.NaN, 0, 0], "xz")).toEqual({ ok: false, reason: "invalid-input" });
  });
});

describe("pictureAngleDegrees", () => {
  const origin: ScreenPoint = { x: 0, y: 0, depth: 0 };
  const at = (x: number, y: number): ScreenPoint => ({ x, y, depth: 0 });

  it("measures the angle as drawn", () => {
    expect(pictureAngleDegrees(at(1, 0), at(0, 2), origin)).toBeCloseTo(90, 12);
    expect(pictureAngleDegrees(at(1, 1), at(3, 3), origin)).toBeCloseTo(0, 12);
    expect(pictureAngleDegrees(at(1, 0), at(-1, 0), origin)).toBeCloseTo(180, 12);
    expect(pictureAngleDegrees(at(1, 0), at(1, 1), origin)).toBeCloseTo(45, 12);
  });

  it("is null when an arrow has no length on screen", () => {
    expect(pictureAngleDegrees(origin, at(1, 0), origin)).toBeNull();
  });
});

describe("true angles never come from projections", () => {
  it("a projection can show perpendicular 4D vectors as opposite, while the true angle stays 90°", () => {
    // a = [1,0,0,0] and b = [0,0,0,1] are perpendicular in 4D.
    // Rotating both 30° in the xw plane: a → [cos30, 0, 0, sin30], b → [−sin30, 0, 0, cos30].
    const a = rotate([1, 0, 0, 0], "xw", Math.PI / 6);
    const b = rotate([0, 0, 0, 1], "xw", Math.PI / 6);
    const truth = analyseVectors(a, b);
    if (!truth.ok || !truth.cosine.defined) throw new Error("expected a defined angle");
    expect(truth.cosine.degrees).toBe(90);

    // Dropping w leaves a → [√3/2, 0, 0] and b → [−1/2, 0, 0]: the picture shows 180°.
    const pa = point(project3to2(point(project4to3(a, { kind: "orthographic" })), FRONT));
    const pb = point(project3to2(point(project4to3(b, { kind: "orthographic" })), FRONT));
    expect(pictureAngleDegrees(pa, pb, { x: 0, y: 0, depth: 0 })).toBeCloseTo(180, 9);
  });

  it("projected points cannot be passed to the similarity maths (type check)", () => {
    const projected: Point3 = { x: 1, y: 2, z: 3 };
    const misuse = () =>
      // @ts-expect-error: analyseVectors takes world vectors (arrays), not projected points
      analyseVectors(projected, projected);
    expect(typeof misuse).toBe("function"); // compiled, never called
  });
});
