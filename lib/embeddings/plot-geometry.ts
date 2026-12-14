/**
 * Pure geometry for the interactive vector plot: a square frame with fixed, equal axes
 * (so angles on screen are true angles and the grid never jumps while editing), plus
 * arrow, angle-arc and label placement. The SVG component only draws what this returns.
 */

export interface Point {
  x: number;
  y: number;
}

export interface PlotFrame {
  /** Width and height of the SVG viewBox. */
  size: number;
  /** Space around the plotted range for labels. */
  padding: number;
  /** Data range shown on both axes. */
  min: number;
  max: number;
}

export const DEFAULT_FRAME: PlotFrame = { size: 360, padding: 26, min: -5, max: 5 };

/** Screen units per data unit; the same on both axes. */
export function unitLength(frame: PlotFrame): number {
  return (frame.size - 2 * frame.padding) / (frame.max - frame.min);
}

/** Data → screen. Screen y grows downwards, so data y is flipped. */
export function toScreen(frame: PlotFrame, x: number, y: number): Point {
  const unit = unitLength(frame);
  return { x: frame.padding + (x - frame.min) * unit, y: frame.size - frame.padding - (y - frame.min) * unit };
}

/** Whole numbers in the frame's range, for grid lines and ticks. */
export function gridValues(frame: PlotFrame): number[] {
  const values: number[] = [];
  for (let v = Math.ceil(frame.min); v <= Math.floor(frame.max); v++) values.push(v);
  return values;
}

/** Moves a segment's end `by` units back towards its start, so an arrowhead ends at the target. */
export function shortenEnd(from: Point, to: Point, by: number): Point {
  const length = Math.hypot(to.x - from.x, to.y - from.y);
  if (length <= by) return from;
  return { x: to.x - ((to.x - from.x) / length) * by, y: to.y - ((to.y - from.y) / length) * by };
}

export interface AngleArc {
  /** SVG path for the arc, centred on the origin. */
  path: string;
  /** Where to put the θ label: just outside the middle of the arc. */
  label: Point;
}

/**
 * The arc for the angle between data vectors a and b, drawn the short way round.
 * Null when either vector is zero or they point the same way (no angle to draw).
 */
export function angleArc(frame: PlotFrame, a: Point, b: Point, radius: number): AngleArc | null {
  if ((a.x === 0 && a.y === 0) || (b.x === 0 && b.y === 0)) return null;
  const start = Math.atan2(a.y, a.x);
  let delta = Math.atan2(b.y, b.x) - start;
  // Normalise to (−π, π]: the short way round. Exactly opposite vectors sweep anticlockwise.
  while (delta <= -Math.PI) delta += 2 * Math.PI;
  while (delta > Math.PI) delta -= 2 * Math.PI;
  if (Math.abs(delta) < 1e-9) return null;

  const origin = toScreen(frame, 0, 0);
  const at = (angle: number, r: number): Point => ({ x: origin.x + r * Math.cos(angle), y: origin.y - r * Math.sin(angle) });
  const from = at(start, radius);
  const to = at(start + delta, radius);
  // Anticlockwise in data space is anticlockwise on screen, which is SVG sweep-flag 0.
  const sweep = delta > 0 ? 0 : 1;
  const r = round(radius);
  return {
    path: `M ${round(from.x)} ${round(from.y)} A ${r} ${r} 0 0 ${sweep} ${round(to.x)} ${round(to.y)}`,
    label: at(start + delta / 2, radius + 14),
  };
}

/** Where to label a vector: a little beyond its tip, kept inside the frame. */
export function tipLabel(frame: PlotFrame, tip: Point, offset = 14): Point {
  const screen = toScreen(frame, tip.x, tip.y);
  const length = Math.hypot(tip.x, tip.y);
  const raw =
    length === 0
      ? { x: screen.x + offset, y: screen.y - offset }
      : { x: screen.x + (tip.x / length) * offset, y: screen.y - (tip.y / length) * offset };
  const inset = 10;
  return {
    x: Math.min(frame.size - inset, Math.max(inset, raw.x)),
    y: Math.min(frame.size - inset, Math.max(inset + 4, raw.y)),
  };
}

const round = (value: number) => Math.round(value * 100) / 100;
