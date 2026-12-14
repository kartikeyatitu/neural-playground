/**
 * Shared types for the visualization engine.
 *
 * World coordinates are plain number arrays (any dimension). Projected coordinates are
 * objects ({ x, y, z } / { x, y, depth }) on purpose: the similarity maths in
 * lib/embeddings/similarity.ts takes number arrays, so TypeScript rejects passing a
 * projected point to it. True similarity can never be computed from a picture.
 */

/** A point or vector in world space: 2, 3 or 4 coordinates (x, y, z, w). */
export type WorldVector = readonly number[];

export type Axis = "x" | "y" | "z" | "w";

/** Index of each axis in a world vector. */
export const AXIS_INDEX = { x: 0, y: 1, z: 2, w: 3 } as const;

/** Planes of rotation in 3D. */
export type Plane3 = "xy" | "xz" | "yz";

/** Planes of rotation in 4D: the three 3D planes plus the three that involve w. */
export type Plane4 = Plane3 | "xw" | "yw" | "zw";

export const PLANES_3D: readonly Plane3[] = ["xy", "xz", "yz"];
export const PLANES_4D: readonly Plane4[] = ["xy", "xz", "yz", "xw", "yw", "zw"];

/** A 3D point produced by projecting a 4D point. Not a world vector. */
export interface Point3 {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

/**
 * A point in view space after projecting to 2D. x points right and y points up (renderers
 * flip y for screens). depth grows towards the viewer: larger depth is drawn on top.
 */
export interface ScreenPoint {
  readonly x: number;
  readonly y: number;
  readonly depth: number;
}
