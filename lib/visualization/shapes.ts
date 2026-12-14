/**
 * Geometry generators in world space (2, 3 or 4 coordinates). They describe shapes; the
 * scene builder projects and styles them. Invalid arguments throw RangeError.
 *
 * The angle arc is drawing geometry only: it needs the sweep between two directions to
 * place its points. The angle shown to learners always comes from analyseVectors()
 * in lib/embeddings/similarity.ts, never from here.
 */
import { add, dot, norm, scale, subtract } from "../embeddings/vector-math";
import { AXIS_INDEX, type Axis, type Plane3, type WorldVector } from "./types";

export interface WorldSegment {
  from: number[];
  to: number[];
}

export interface AxisLine extends WorldSegment {
  axis: Axis;
}

const AXES: readonly Axis[] = ["x", "y", "z", "w"];

/** Most grid lines one call may produce, to keep scenes small enough to draw. */
export const MAX_GRID_LINES = 400;

function assertDimension(dimension: number): void {
  if (!Number.isInteger(dimension) || dimension < 2 || dimension > 4) {
    throw new RangeError(`Dimension must be 2, 3 or 4, got ${dimension}`);
  }
}

function assertPositive(name: string, value: number): void {
  if (!Number.isFinite(value) || value <= 0) throw new RangeError(`${name} must be a positive number`);
}

const unitAlong = (axisIndex: number, dimension: number, length: number) =>
  Array.from({ length: dimension }, (_, i) => (i === axisIndex ? length : 0));

/** One line per axis, from −length to +length through the origin. */
export function axes(dimension: number, length: number): AxisLine[] {
  assertDimension(dimension);
  assertPositive("Axis length", length);
  return AXES.slice(0, dimension).map((axis) => ({
    axis,
    from: unitAlong(AXIS_INDEX[axis], dimension, -length),
    to: unitAlong(AXIS_INDEX[axis], dimension, length),
  }));
}

/**
 * Grid lines in one coordinate plane, every `step` units out to ±extent. The lines through 0
 * are left out because the axes are drawn there.
 */
export function gridLines(plane: Plane3, extent: number, step: number, dimension = 3): WorldSegment[] {
  assertDimension(dimension);
  assertPositive("Grid extent", extent);
  assertPositive("Grid step", step);
  const [first, second] = plane.split("") as ["x" | "y" | "z", "x" | "y" | "z"];
  const a = AXIS_INDEX[first];
  const b = AXIS_INDEX[second];
  if (a >= dimension || b >= dimension) throw new RangeError(`The ${plane} plane does not exist in ${dimension}D`);

  const count = Math.floor(extent / step + 1e-9);
  if (count * 4 > MAX_GRID_LINES) throw new RangeError(`A grid of ${count * 4} lines is too large to draw`);

  const point = (u: number, v: number) => Array.from({ length: dimension }, (_, i) => (i === a ? u : i === b ? v : 0));
  const lines: WorldSegment[] = [];
  for (let k = -count; k <= count; k++) {
    if (k === 0) continue;
    const at = k * step;
    lines.push({ from: point(at, -extent), to: point(at, extent) }); // parallel to the second axis
    lines.push({ from: point(-extent, at), to: point(extent, at) }); // parallel to the first axis
  }
  return lines;
}

export interface ArrowGeometry extends WorldSegment {
  /** Unit vector in the arrow's direction, or null for a zero-length arrow. */
  direction: number[] | null;
}

/** An arrow from `from` to `to`. The arrowhead is added when projecting, so it faces the viewer. */
export function arrow(from: WorldVector, to: WorldVector): ArrowGeometry {
  if (from.length !== to.length) throw new RangeError("Arrow endpoints must have the same dimension");
  if (![...from, ...to].every(Number.isFinite)) throw new RangeError("Arrow endpoints must be finite");
  const delta = subtract(to, from);
  const length = norm(delta);
  return { from: [...from], to: [...to], direction: length === 0 ? null : scale(delta, 1 / length) };
}

/**
 * Points along the arc between the directions of a and b, at `radius` from the origin and in
 * the plane they span: p(t) = radius · (cos(tθ) u + sin(tθ) v) for t from 0 to 1, where u is
 * a's direction and v the unit vector perpendicular to u towards b.
 *
 * Returns [] when either vector is zero or both point the same way (no angle to draw). For
 * exactly opposite vectors every plane through them qualifies, so the first coordinate axis
 * not parallel to a is used, which keeps the result deterministic.
 */
export function angleArc(a: WorldVector, b: WorldVector, radius: number, segments = 24): number[][] {
  if (a.length !== b.length) throw new RangeError("Vectors must have the same dimension");
  if (![...a, ...b].every(Number.isFinite)) throw new RangeError("Vectors must be finite");
  assertPositive("Arc radius", radius);
  if (!Number.isInteger(segments) || segments < 1 || segments > 360) throw new RangeError("Segments must be 1 to 360");

  const lengthA = norm(a);
  const lengthB = norm(b);
  if (lengthA === 0 || lengthB === 0) return [];
  const u = scale(a, 1 / lengthA);
  const bHat = scale(b, 1 / lengthB);

  let perpendicular = subtract(bHat, scale(u, dot(u, bHat)));
  let sweep = Math.atan2(norm(perpendicular), dot(u, bHat));
  if (sweep < 1e-9) return [];

  if (norm(perpendicular) < 1e-9) {
    // Opposite directions: pick the first axis that is not parallel to a.
    const axis = u.map((_, i) => u.map((__, j) => (i === j ? 1 : 0))).find((e) => Math.abs(dot(e, u)) < 1 - 1e-9) ?? u;
    perpendicular = subtract(axis, scale(u, dot(u, axis)));
    sweep = Math.PI;
  }
  const v = scale(perpendicular, 1 / norm(perpendicular));

  return Array.from({ length: segments + 1 }, (_, k) => {
    const angle = (k / segments) * sweep;
    return scale(add(scale(u, Math.cos(angle)), scale(v, Math.sin(angle))), radius);
  });
}

export interface Tesseract {
  /** 16 points with every coordinate ±halfSize. Vertex i has coordinate k positive when bit k of i is set. */
  vertices: number[][];
  /** 32 pairs of vertex indices that differ in exactly one coordinate. */
  edges: [number, number][];
}

/** The 4D hypercube centred on the origin, with edge length 2 × halfSize. */
export function tesseract(halfSize = 1): Tesseract {
  assertPositive("Tesseract size", halfSize);
  const vertices = Array.from({ length: 16 }, (_, i) =>
    Array.from({ length: 4 }, (__, k) => ((i >> k) & 1 ? halfSize : -halfSize)),
  );
  const edges: [number, number][] = [];
  for (let i = 0; i < 16; i++) {
    for (let k = 0; k < 4; k++) {
      const j = i ^ (1 << k);
      if (i < j) edges.push([i, j]);
    }
  }
  return { vertices, edges };
}
