/**
 * Builds the scene objects for a vector diagram in 3D or 4D world space: axes with labels,
 * an optional floor grid, one arrow per vector, the angle arc between a compared pair and
 * an optional projection line. Pure; buildScene() then projects it for any view.
 */
import { projectOnto } from "../embeddings/similarity";
import { norm } from "../embeddings/vector-math";
import type { SceneObject, SceneTone } from "./scene";
import { angleArc, axes, gridLines, tesseract } from "./shapes";

export interface SceneVector {
  id: string;
  label: string;
  coords: readonly number[];
  tone: SceneTone;
}

export interface VectorSceneSpec {
  dimension: 3 | 4;
  vectors: readonly SceneVector[];
  /** IDs of the two vectors whose angle (and projection) to draw, or null. */
  compare: readonly [string, string] | null;
  /** Half-length of each axis. */
  axisLength: number;
  grid: boolean;
  /** Draw the projection of the first compared vector onto the second. */
  projectionLine: boolean;
}

const scaleTo = (v: readonly number[], factor: number) => v.map((x) => x * factor);

export function vectorSceneObjects(spec: VectorSceneSpec): SceneObject[] {
  const { dimension, axisLength } = spec;
  const objects: SceneObject[] = [];

  if (spec.grid) {
    gridLines("xz", axisLength, 1, dimension).forEach((line, i) =>
      objects.push({ kind: "line", id: `grid-${i}`, from: line.from, to: line.to, tone: "grid" }),
    );
  }
  for (const line of axes(dimension, axisLength)) {
    objects.push({ kind: "line", id: `axis-${line.axis}`, from: line.from, to: line.to, tone: "axis" });
    objects.push({ kind: "label", id: `axis-label-${line.axis}`, at: scaleTo(line.to, 1.1), text: line.axis, tone: "axis" });
  }

  for (const vector of spec.vectors) {
    if (vector.coords.length !== dimension) continue;
    objects.push({ kind: "arrow", id: `vector-${vector.id}`, from: new Array<number>(dimension).fill(0), to: vector.coords, tone: vector.tone });
    // Label just beyond the tip; at the origin for a zero vector.
    const length = norm(vector.coords);
    const at = length === 0 ? vector.coords : scaleTo(vector.coords, 1 + 0.6 / length);
    objects.push({ kind: "label", id: `label-${vector.id}`, at, text: vector.label, tone: vector.tone });
  }

  if (spec.compare) {
    const a = spec.vectors.find((v) => v.id === spec.compare?.[0]);
    const b = spec.vectors.find((v) => v.id === spec.compare?.[1]);
    if (a && b && a.coords.length === dimension && b.coords.length === dimension && a.id !== b.id) {
      const radius = Math.min(1.5, Math.max(0.4, 0.35 * Math.min(norm(a.coords), norm(b.coords))));
      const arc = angleArc(a.coords, b.coords, radius, 24);
      if (arc.length > 1) objects.push({ kind: "polyline", id: "angle-arc", points: arc, tone: "axis" });
      if (spec.projectionLine) {
        const foot = projectOnto(a.coords, b.coords);
        if (foot) {
          objects.push({ kind: "line", id: "projection-drop", from: a.coords, to: foot, tone: a.tone, dashed: true });
          objects.push({ kind: "point", id: "projection-foot", at: foot, tone: a.tone });
        }
      }
    }
  }
  return objects;
}

export type TesseractEdgeGroup = "w-positive" | "w-negative" | "w-connecting";

/**
 * The tesseract as scene objects: 32 edges grouped by the cube they belong to (w = +s or
 * w = −s) or as the 8 edges running along w that connect the two cubes, plus 16 vertices.
 */
export function tesseractSceneObjects(halfSize = 1): { objects: SceneObject[]; groups: Record<TesseractEdgeGroup, number> } {
  const { vertices, edges } = tesseract(halfSize);
  const groups: Record<TesseractEdgeGroup, number> = { "w-positive": 0, "w-negative": 0, "w-connecting": 0 };
  const tone: Record<TesseractEdgeGroup, SceneTone> = { "w-positive": "primary", "w-negative": "secondary", "w-connecting": "accent" };
  const objects: SceneObject[] = edges.map(([i, j], index) => {
    const a = vertices[i] ?? [];
    const b = vertices[j] ?? [];
    const group: TesseractEdgeGroup = a[3] !== b[3] ? "w-connecting" : (a[3] ?? 0) > 0 ? "w-positive" : "w-negative";
    groups[group] += 1;
    return { kind: "line", id: `edge-${index}`, from: a, to: b, tone: tone[group] };
  });
  vertices.forEach((v, i) => objects.push({ kind: "point", id: `vertex-${i}`, at: v, tone: "grid" }));
  return { objects, groups };
}
