/**
 * Pure helpers for drawing a Scene as SVG: view space (y up, units) → SVG space (y down,
 * pixels), arrowhead triangles, and a depth cue. No DOM, no React.
 */
import type { Scene } from "./scene";

export interface Viewport {
  /** Width and height of the square SVG viewBox. */
  size: number;
  /** View-space distance from the centre to the edge of the drawing area. */
  extent: number;
  /** Space around the drawing area, in SVG units. */
  padding: number;
}

export const DEFAULT_VIEWPORT: Viewport = { size: 400, extent: 6.5, padding: 12 };

export function svgScale(viewport: Viewport): number {
  return (viewport.size / 2 - viewport.padding) / viewport.extent;
}

/** View point → SVG point. The centre of the viewBox is the view-space origin; y is flipped. */
export function toSvg(viewport: Viewport, point: { x: number; y: number }): { x: number; y: number } {
  const scale = svgScale(viewport);
  const centre = viewport.size / 2;
  return { x: centre + point.x * scale, y: centre - point.y * scale };
}

/**
 * The three corners of an arrowhead whose tip is at `tip` (SVG space), pointing along
 * `direction` (a unit vector in view space, y up), as an SVG `points` string.
 */
export function arrowheadPoints(tip: { x: number; y: number }, direction: { x: number; y: number }, length = 11, halfWidth = 4.5): string {
  const dx = direction.x;
  const dy = -direction.y; // view y up → SVG y down
  const baseX = tip.x - dx * length;
  const baseY = tip.y - dy * length;
  const corners = [
    [tip.x, tip.y],
    [baseX - dy * halfWidth, baseY + dx * halfWidth],
    [baseX + dy * halfWidth, baseY - dx * halfWidth],
  ];
  return corners.map(([x, y]) => `${round(x ?? 0)},${round(y ?? 0)}`).join(" ");
}

/** The depth range of a scene's items, for fading far-away geometry. */
export function depthRange(scene: Scene): { min: number; max: number } {
  const depths = scene.items.map((item) => item.depth);
  if (depths.length === 0) return { min: 0, max: 0 };
  return { min: Math.min(...depths), max: Math.max(...depths) };
}

/** Opacity from 0.4 (farthest) to 1 (nearest); 1 when everything is at one depth. */
export function depthOpacity(depth: number, range: { min: number; max: number }): number {
  const span = range.max - range.min;
  if (!(span > 1e-9) || !Number.isFinite(depth)) return 1;
  const t = Math.min(1, Math.max(0, (depth - range.min) / span));
  return round(0.4 + 0.6 * t);
}

const round = (value: number) => Math.round(value * 100) / 100;
