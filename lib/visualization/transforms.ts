/**
 * Rotations in 3D and 4D as matrices.
 *
 * Convention (documented once, used everywhere): a rotation by angle α in the plane of
 * axes i and j turns axis i towards axis j:
 *
 *   xᵢ' = xᵢ cos α − xⱼ sin α
 *   xⱼ' = xᵢ sin α + xⱼ cos α
 *
 * every other coordinate is unchanged. For the xy plane this is the usual anticlockwise
 * rotation about z. Rotations preserve lengths, dot products and angles.
 *
 * Invalid arguments (wrong dimensions, a w-plane in 3D, non-finite numbers) throw RangeError:
 * they are programming errors. Code that handles learner input validates first.
 */
import { AXIS_INDEX, type Plane4, type WorldVector } from "./types";

export type Dimension = 3 | 4;

/** A square matrix as rows. */
export type TransformMatrix = readonly (readonly number[])[];

export interface PlaneRotation {
  plane: Plane4;
  /** Radians. */
  angle: number;
}

function assertDimension(dimension: number): asserts dimension is Dimension {
  if (dimension !== 3 && dimension !== 4) throw new RangeError(`Dimension must be 3 or 4, got ${dimension}`);
}

function planeAxes(plane: Plane4, dimension: Dimension): [number, number] {
  const [first, second] = plane.split("") as [keyof typeof AXIS_INDEX, keyof typeof AXIS_INDEX];
  const i = AXIS_INDEX[first];
  const j = AXIS_INDEX[second];
  if (i >= dimension || j >= dimension) {
    throw new RangeError(`The ${plane} plane does not exist in ${dimension}D`);
  }
  return [i, j];
}

export function identity(dimension: Dimension): number[][] {
  assertDimension(dimension);
  return Array.from({ length: dimension }, (_, r) => Array.from({ length: dimension }, (_, c) => (r === c ? 1 : 0)));
}

/** The matrix for a rotation by `angle` radians in `plane`. */
export function rotationMatrix(dimension: Dimension, plane: Plane4, angle: number): number[][] {
  assertDimension(dimension);
  if (!Number.isFinite(angle)) throw new RangeError("Rotation angle must be a finite number");
  const [i, j] = planeAxes(plane, dimension);
  const m = identity(dimension);
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  m[i]![i] = cos;
  m[i]![j] = -sin;
  m[j]![i] = sin;
  m[j]![j] = cos;
  return m;
}

/** Matrix product a · b: applying the result equals applying b first, then a. */
export function multiply(a: TransformMatrix, b: TransformMatrix): number[][] {
  const n = a.length;
  if (n === 0 || b.length !== n || a.some((row) => row.length !== n) || b.some((row) => row.length !== n)) {
    throw new RangeError("Matrices must be square and the same size");
  }
  return a.map((row) => row.map((_, c) => row.reduce((sum, value, k) => sum + value * (b[k]?.[c] ?? 0), 0)));
}

/**
 * One matrix for a sequence of rotations, applied in the order given:
 * compose(3, [r1, r2]) rotates by r1 first, then r2. An empty list gives the identity.
 */
export function compose(dimension: Dimension, rotations: readonly PlaneRotation[]): number[][] {
  return rotations.reduce<number[][]>(
    (matrix, rotation) => multiply(rotationMatrix(dimension, rotation.plane, rotation.angle), matrix),
    identity(dimension),
  );
}

/** M · v. Returns a new array; the input is never changed. */
export function apply(matrix: TransformMatrix, v: WorldVector): number[] {
  if (matrix.length !== v.length || matrix.some((row) => row.length !== v.length)) {
    throw new RangeError(`A ${matrix.length}×${matrix[0]?.length ?? 0} matrix cannot transform a ${v.length}D vector`);
  }
  if (!v.every(Number.isFinite)) throw new RangeError("Vector coordinates must be finite numbers");
  return matrix.map((row) => row.reduce((sum, value, k) => sum + value * (v[k] ?? 0), 0));
}

/** Rotate one vector by `angle` radians in `plane`. Its dimension (3 or 4) sets the space. */
export function rotate(v: WorldVector, plane: Plane4, angle: number): number[] {
  assertDimension(v.length);
  return apply(rotationMatrix(v.length, plane, angle), v);
}

/** Rows become columns. For a rotation matrix the transpose is its inverse. */
export function transpose(m: TransformMatrix): number[][] {
  const columns = m[0]?.length ?? 0;
  if (m.some((row) => row.length !== columns)) throw new RangeError("Every row must have the same length");
  return Array.from({ length: columns }, (_, c) => m.map((row) => row[c] ?? 0));
}

export type Axis3 = "x" | "y" | "z";

/**
 * 3D rotation about an axis by the right-hand rule (thumb along the axis, fingers curl the
 * positive way): about x turns y towards z, about y turns z towards x, about z turns x towards y.
 * Expressed with the plane convention above: x → yz(+α), y → xz(−α), z → xy(+α).
 */
export function axisRotation(axis: Axis3, angle: number): number[][] {
  if (axis === "x") return rotationMatrix(3, "yz", angle);
  if (axis === "y") return rotationMatrix(3, "xz", -angle);
  return rotationMatrix(3, "xy", angle);
}

export const degreesToRadians = (degrees: number) => (degrees * Math.PI) / 180;
export const radiansToDegrees = (radians: number) => (radians * 180) / Math.PI;
