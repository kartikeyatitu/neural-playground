/**
 * A renderer-neutral scene: what to draw, where, and in which order, with no dependency on
 * React, the DOM, SVG or three.js. An SVG renderer draws it today; another renderer could
 * draw the same description later.
 *
 * Pipeline for every world point:
 *   validate → (4D: rotate in 4D, project to 3D) → camera or axis-plane view → ScreenPoint
 *
 * Drawing order: items are sorted by layer (geometry, then labels on top), then by depth
 * from far to near (painter's algorithm). A long segment that runs from far to near is split
 * into pieces (see splitSegment), each sorted by its own depth, so where two lines cross the
 * nearer one is drawn on top. Sorting is still per piece, not per pixel: two pieces that
 * cross at almost the same depth may tie. That is fine for line art (axes, arrows,
 * wireframes), and is why this scene does not support solid filled surfaces.
 *
 * buildScene never throws. Objects that cannot be drawn are skipped and reported in `issues`.
 */
import { clampCamera, type CameraState } from "./camera";
import { planeView, project3to2, project4to3, type Projection2, type Projection4, type ProjectionFailure } from "./projection";
import { apply, compose, type PlaneRotation } from "./transforms";
import type { Plane3, Point3, ScreenPoint, WorldVector } from "./types";

/** Named styles; each renderer maps them to colours. Keeps the scene free of presentation. */
export type SceneTone = "axis" | "grid" | "primary" | "secondary" | "accent" | "muted";

/** World-space objects a caller asks to draw. Coordinates have `dimension` entries. */
export type SceneObject =
  | { kind: "line"; id: string; from: WorldVector; to: WorldVector; tone: SceneTone; dashed?: boolean }
  | { kind: "arrow"; id: string; from: WorldVector; to: WorldVector; tone: SceneTone }
  | { kind: "polyline"; id: string; points: readonly WorldVector[]; tone: SceneTone }
  | { kind: "point"; id: string; at: WorldVector; tone: SceneTone }
  | { kind: "label"; id: string; at: WorldVector; text: string; tone: SceneTone };

export type SceneView = { kind: "camera"; camera: CameraState; projection?: Projection2 } | { kind: "plane"; plane: Plane3 };

export interface SceneInput {
  dimension: 3 | 4;
  objects: readonly SceneObject[];
  view: SceneView;
  /** 4D only: rotations applied before projecting to 3D, in order. */
  rotation4?: readonly PlaneRotation[];
  /** 4D only: how to project to 3D. Required when dimension is 4. */
  projection4?: Projection4;
  /** Hide objects without removing them. */
  hidden?: readonly string[];
}

/** Draw order layer: geometry first, labels always on top. */
export type SceneLayer = 0 | 1;

export type SceneItem =
  | {
      kind: "segment";
      id: string;
      from: ScreenPoint;
      to: ScreenPoint;
      depth: number;
      layer: SceneLayer;
      tone: SceneTone;
      dashed: boolean;
      /** Set when this is one piece of a split segment: renderers should not round its ends. */
      piece?: {
        index: number;
        count: number;
        /** View-space distance from the start of the whole segment, to keep dashes continuous. */
        offset: number;
      };
    }
  | {
      kind: "arrowhead";
      id: string;
      tip: ScreenPoint;
      /** Unit direction on screen in which the arrow points. */
      direction: { x: number; y: number };
      depth: number;
      layer: SceneLayer;
      tone: SceneTone;
    }
  | { kind: "polyline"; id: string; points: ScreenPoint[]; depth: number; layer: SceneLayer; tone: SceneTone }
  | { kind: "point"; id: string; at: ScreenPoint; depth: number; layer: SceneLayer; tone: SceneTone }
  | { kind: "label"; id: string; at: ScreenPoint; text: string; depth: number; layer: SceneLayer; tone: SceneTone };

export type SceneIssueReason = "dimension-mismatch" | "missing-projection" | "invalid-camera" | "empty-object" | ProjectionFailure;

export interface SceneIssue {
  /** The object that could not be drawn, or "scene" for a problem with the whole input. */
  id: string;
  reason: SceneIssueReason;
}

export interface Scene {
  items: SceneItem[];
  issues: SceneIssue[];
}

/** Arrows shorter than this on screen are drawn as a point: they point at the viewer. */
export const MIN_SCREEN_ARROW = 1e-6;

const mean = (values: readonly number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;

/** A split segment's pieces each span at most this much depth (view units, about world units). */
export const MAX_PIECE_DEPTH = 1;
/** Upper bound on pieces per segment, to keep the number of drawn elements small. */
export const MAX_PIECES = 16;

type SegmentItem = Extract<SceneItem, { kind: "segment" }>;

/**
 * Splits a segment into pieces that each span at most MAX_PIECE_DEPTH of depth, so each can be
 * depth-sorted on its own. The projection of a straight line is a straight line, so
 * interpolating on screen draws exactly the same line; depth is interpolated with it.
 * A segment that stays at about one depth is returned unchanged, with its own id.
 */
export function splitSegment(segment: SegmentItem): SegmentItem[] {
  const { from, to } = segment;
  const count = Math.min(MAX_PIECES, Math.max(1, Math.ceil(Math.abs(to.depth - from.depth) / MAX_PIECE_DEPTH)));
  if (count === 1) return [segment];
  const at = (t: number): ScreenPoint => ({
    x: from.x + (to.x - from.x) * t,
    y: from.y + (to.y - from.y) * t,
    depth: from.depth + (to.depth - from.depth) * t,
  });
  const length = Math.hypot(to.x - from.x, to.y - from.y);
  return Array.from({ length: count }, (_, index) => {
    const a = at(index / count);
    const b = at((index + 1) / count);
    return { ...segment, id: `${segment.id}#${index}`, from: a, to: b, depth: mean([a.depth, b.depth]), piece: { index, count, offset: (length * index) / count } };
  });
}

/**
 * Projects world points through exactly the pipeline buildScene uses (4D rotation and
 * projection, then the view), returning null for points that cannot be projected. Used to
 * measure what the picture shows, e.g. the on-screen angle; never for true similarity.
 */
export function projectWorldPoints(input: Omit<SceneInput, "objects" | "hidden">, points: readonly WorldVector[]): (ScreenPoint | null)[] {
  const scene = buildScene({
    ...input,
    objects: points.map((at, index) => ({ kind: "point" as const, id: `p${index}`, at, tone: "muted" as const })),
  });
  return points.map((_, index) => {
    const item = scene.items.find((candidate) => candidate.id === `p${index}`);
    return item?.kind === "point" ? item.at : null;
  });
}

export function buildScene(input: SceneInput): Scene {
  const issues: SceneIssue[] = [];
  const items: SceneItem[] = [];
  const hidden = input.hidden ?? [];

  if (input.dimension === 4 && !input.projection4) {
    return { items: [], issues: [{ id: "scene", reason: "missing-projection" }] };
  }

  let view = input.view;
  if (view.kind === "camera") {
    const { yaw, pitch, zoom } = view.camera;
    const valid = [yaw, pitch, zoom].every(Number.isFinite) && zoom > 0;
    if (!valid) issues.push({ id: "scene", reason: "invalid-camera" });
    view = { ...view, camera: clampCamera(view.camera) };
  }

  let rotation: number[][] | null = null;
  if (input.dimension === 4 && input.rotation4 && input.rotation4.length > 0) {
    const angles = input.rotation4.map((r) => r.angle);
    if (!angles.every(Number.isFinite)) return { items: [], issues: [{ id: "scene", reason: "invalid-input" }] };
    rotation = compose(4, input.rotation4);
  }

  /** World point → screen point, or the reason it cannot be projected. */
  const project = (v: WorldVector): { ok: true; point: ScreenPoint } | { ok: false; reason: SceneIssueReason } => {
    if (v.length !== input.dimension) return { ok: false, reason: "dimension-mismatch" };
    if (!v.every(Number.isFinite)) return { ok: false, reason: "invalid-input" };
    let p3: WorldVector | Point3 = v;
    if (input.dimension === 4 && input.projection4) {
      const rotated = rotation ? apply(rotation, v) : v;
      const projected = project4to3(rotated, input.projection4);
      if (!projected.ok) return projected;
      p3 = projected.point;
    }
    return view.kind === "camera" ? project3to2(p3, view.camera, view.projection) : planeView(p3, view.plane);
  };

  /** Projects all points of one object; records an issue and returns null if any fails. */
  const projectAll = (id: string, points: readonly WorldVector[]): ScreenPoint[] | null => {
    if (points.length === 0) {
      issues.push({ id, reason: "empty-object" });
      return null;
    }
    const out: ScreenPoint[] = [];
    for (const point of points) {
      const result = project(point);
      if (!result.ok) {
        issues.push({ id, reason: result.reason });
        return null;
      }
      out.push(result.point);
    }
    return out;
  };

  for (const object of input.objects) {
    if (hidden.includes(object.id)) continue;
    switch (object.kind) {
      case "line": {
        const p = projectAll(object.id, [object.from, object.to]);
        if (!p) break;
        const [from, to] = p as [ScreenPoint, ScreenPoint];
        items.push(...splitSegment({ kind: "segment", id: object.id, from, to, depth: mean([from.depth, to.depth]), layer: 0, tone: object.tone, dashed: object.dashed ?? false }));
        break;
      }
      case "arrow": {
        const p = projectAll(object.id, [object.from, object.to]);
        if (!p) break;
        const [from, to] = p as [ScreenPoint, ScreenPoint];
        const dx = to.x - from.x;
        const dy = to.y - from.y;
        const length = Math.hypot(dx, dy);
        if (length < MIN_SCREEN_ARROW) {
          // Pointing straight at (or away from) the viewer: no visible direction to draw.
          items.push({ kind: "point", id: object.id, at: to, depth: to.depth, layer: 0, tone: object.tone });
          break;
        }
        items.push(...splitSegment({ kind: "segment", id: `${object.id}:shaft`, from, to, depth: mean([from.depth, to.depth]), layer: 0, tone: object.tone, dashed: false }));
        items.push({ kind: "arrowhead", id: `${object.id}:head`, tip: to, direction: { x: dx / length, y: dy / length }, depth: to.depth, layer: 0, tone: object.tone });
        break;
      }
      case "polyline": {
        const p = projectAll(object.id, object.points);
        if (!p) break;
        items.push({ kind: "polyline", id: object.id, points: p, depth: mean(p.map((q) => q.depth)), layer: 0, tone: object.tone });
        break;
      }
      case "point": {
        const p = projectAll(object.id, [object.at]);
        if (!p) break;
        const [at] = p as [ScreenPoint];
        items.push({ kind: "point", id: object.id, at, depth: at.depth, layer: 0, tone: object.tone });
        break;
      }
      case "label": {
        if (object.text.trim() === "") {
          issues.push({ id: object.id, reason: "empty-object" });
          break;
        }
        const p = projectAll(object.id, [object.at]);
        if (!p) break;
        const [at] = p as [ScreenPoint];
        items.push({ kind: "label", id: object.id, at, text: object.text, depth: at.depth, layer: 1, tone: object.tone });
        break;
      }
    }
  }

  // Stable sort: layer first, then far (small depth) to near. Equal keys keep input order.
  const ordered = items
    .map((item, index) => ({ item, index }))
    .sort((a, b) => a.item.layer - b.item.layer || a.item.depth - b.item.depth || a.index - b.index)
    .map(({ item }) => item);

  return { items: ordered, issues };
}
