/**
 * Projections: 4D → 3D, 3D → 2D (through a camera), and axis-plane views.
 *
 * Every function here returns a result object instead of throwing, because its inputs can
 * come from learners. Projected points are objects, not number arrays, so they cannot be
 * passed to the similarity maths (see types.ts): projections are for drawing only.
 *
 * 4D → 3D
 *   orthographic: (x, y, z, w) → (x, y, z)                       (w is dropped)
 *   perspective:  (x, y, z, w) → (x, y, z) · D / (D − w)
 *     A viewer sits at distance D along the w axis. Points with larger w are nearer the
 *     viewer and appear larger. The denominator D − w must stay above `minDenominator`;
 *     otherwise the point is at, behind or too close to the viewer and is rejected.
 *     For coordinates within ±L in 4D, |w| ≤ ‖v‖ ≤ 2L after any rotation, so choosing
 *     D > 2L + minDenominator (see minimumViewerDistance) guarantees every point projects.
 *
 * 3D → 2D (camera)
 *   rotate by yaw in the xz plane, then by pitch in the yz plane, then
 *   orthographic: screen = (x, y) · zoom, depth = z
 *   perspective:  screen = (x, y) · zoom · d / (d − z), depth = z   (camera at distance d on z)
 */
import { apply, compose } from "./transforms";
import type { CameraState } from "./camera";
import { AXIS_INDEX, type Plane3, type Point3, type ScreenPoint, type WorldVector } from "./types";

export type ProjectionFailure = "invalid-input" | "invalid-config" | "too-close";

export type ProjectionResult<T> = { ok: true; point: T } | { ok: false; reason: ProjectionFailure };

export type Projection4 =
  | { kind: "orthographic" }
  | {
      kind: "perspective";
      /** Distance D from the 3D "screen" (w = 0) to the viewer along w. */
      viewerDistance: number;
      /** Smallest allowed D − w. Must be positive. */
      minDenominator: number;
    };

export type Projection2 =
  | { kind: "orthographic" }
  | { kind: "perspective"; cameraDistance: number; minDenominator: number };

const finite = (v: WorldVector) => v.every(Number.isFinite);

/**
 * The smallest viewer distance that can project every 4D point whose coordinates are within
 * ±limit, after any rotation, with at least `minDenominator` to spare.
 * The longest such vector has length limit × √4 = 2 × limit.
 */
export function minimumViewerDistance(limit: number, minDenominator: number): number {
  return limit * Math.sqrt(4) + minDenominator;
}

export function project4to3(v: WorldVector, projection: Projection4): ProjectionResult<Point3> {
  if (v.length !== 4 || !finite(v)) return { ok: false, reason: "invalid-input" };
  const [x = 0, y = 0, z = 0, w = 0] = v;
  if (projection.kind === "orthographic") return { ok: true, point: { x, y, z } };

  const { viewerDistance: d, minDenominator } = projection;
  if (!Number.isFinite(d) || d <= 0 || !Number.isFinite(minDenominator) || minDenominator <= 0) {
    return { ok: false, reason: "invalid-config" };
  }
  const denominator = d - w;
  if (denominator < minDenominator) return { ok: false, reason: "too-close" };
  const factor = d / denominator;
  return { ok: true, point: { x: x * factor, y: y * factor, z: z * factor } };
}

/** Accepts a 3D world vector or a Point3 from a 4D projection. */
export function toPoint3(v: WorldVector | Point3): ProjectionResult<Point3> {
  if (Array.isArray(v)) {
    const vector = v as WorldVector;
    if (vector.length !== 3 || !finite(vector)) return { ok: false, reason: "invalid-input" };
    return { ok: true, point: { x: vector[0] ?? 0, y: vector[1] ?? 0, z: vector[2] ?? 0 } };
  }
  const point = v as Point3;
  if (![point.x, point.y, point.z].every(Number.isFinite)) return { ok: false, reason: "invalid-input" };
  return { ok: true, point };
}

/** Rotates a 3D point into camera space: yaw in the xz plane, then pitch in the yz plane. */
export function toCameraSpace(point: Point3, camera: CameraState): Point3 {
  const matrix = compose(3, [
    { plane: "xz", angle: camera.yaw },
    { plane: "yz", angle: camera.pitch },
  ]);
  const [x = 0, y = 0, z = 0] = apply(matrix, [point.x, point.y, point.z]);
  return { x, y, z };
}

export function project3to2(
  v: WorldVector | Point3,
  camera: CameraState,
  projection: Projection2 = { kind: "orthographic" },
): ProjectionResult<ScreenPoint> {
  const input = toPoint3(v);
  if (!input.ok) return input;
  if (![camera.yaw, camera.pitch, camera.zoom].every(Number.isFinite) || camera.zoom <= 0) {
    return { ok: false, reason: "invalid-config" };
  }
  const p = toCameraSpace(input.point, camera);

  if (projection.kind === "orthographic") {
    return { ok: true, point: { x: p.x * camera.zoom, y: p.y * camera.zoom, depth: p.z } };
  }
  const { cameraDistance: d, minDenominator } = projection;
  if (!Number.isFinite(d) || d <= 0 || !Number.isFinite(minDenominator) || minDenominator <= 0) {
    return { ok: false, reason: "invalid-config" };
  }
  const denominator = d - p.z;
  if (denominator < minDenominator) return { ok: false, reason: "too-close" };
  const factor = (camera.zoom * d) / denominator;
  return { ok: true, point: { x: p.x * factor, y: p.y * factor, depth: p.z } };
}

/**
 * Looking straight down one axis: XY shows (x, y), XZ shows (x, z), YZ shows (y, z).
 * depth is the coordinate left out, so points with a larger hidden coordinate draw on top.
 */
export function planeView(v: WorldVector | Point3, plane: Plane3): ProjectionResult<ScreenPoint> {
  const input = toPoint3(v);
  if (!input.ok) return input;
  const coords = [input.point.x, input.point.y, input.point.z];
  const [first, second] = plane.split("") as ["x" | "y" | "z", "x" | "y" | "z"];
  const hidden = 3 - AXIS_INDEX[first] - AXIS_INDEX[second];
  return {
    ok: true,
    point: { x: coords[AXIS_INDEX[first]] ?? 0, y: coords[AXIS_INDEX[second]] ?? 0, depth: coords[hidden] ?? 0 },
  };
}

/**
 * The angle between two arrows as they appear in a 2D picture, in degrees (0 to 180), or
 * null if either arrow has zero length on screen. This describes the drawing only and is
 * generally NOT the true angle between the original vectors; label it accordingly.
 */
export function pictureAngleDegrees(a: ScreenPoint, b: ScreenPoint, origin: ScreenPoint): number | null {
  const ax = a.x - origin.x;
  const ay = a.y - origin.y;
  const bx = b.x - origin.x;
  const by = b.y - origin.y;
  if (Math.hypot(ax, ay) === 0 || Math.hypot(bx, by) === 0) return null;
  const angle = Math.abs(Math.atan2(ax * by - ay * bx, ax * bx + ay * by));
  return (angle * 180) / Math.PI;
}
