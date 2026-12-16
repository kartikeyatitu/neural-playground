/**
 * Pure helpers for the lesson heatmap and line-chart blocks: scales, colours and paths.
 * No React here, so the arithmetic is unit-tested directly.
 */

export type Range = readonly [number, number];

/** Maps `value` from `domain` linearly onto `range`. A zero-width domain maps to the range's midpoint. */
export function linearScale(domain: Range, range: Range): (value: number) => number {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0;
  return (value) => (span === 0 ? (r0 + r1) / 2 : r0 + ((value - d0) / span) * (r1 - r0));
}

/** RGB end points of the diverging heatmap scale (Tailwind amber-400, the surface colour, blue-400). */
export const NEGATIVE_RGB = [251, 191, 36] as const;
export const NEUTRAL_RGB = [23, 36, 58] as const;
export const POSITIVE_RGB = [96, 165, 250] as const;

const mix = (from: readonly number[], to: readonly number[], t: number) =>
  from.map((channel, i) => Math.round(channel + ((to[i] ?? channel) - channel) * t));

/**
 * Colour of a value on a diverging scale: the neutral surface colour at 0, amber towards
 * range[0] (negative) and blue towards range[1] (positive). Values outside the range are clamped.
 */
export function divergingColor(value: number, range: Range): string {
  const [low, high] = range;
  const t = value < 0 ? Math.min(1, low === 0 ? 0 : value / low) : Math.min(1, high === 0 ? 0 : value / high);
  const rgb = mix(NEUTRAL_RGB, value < 0 ? NEGATIVE_RGB : POSITIVE_RGB, Math.max(0, t));
  return `rgb(${rgb.join(", ")})`;
}

/** An SVG path through the points (x[i], y[i]), already in screen coordinates. */
export function polylinePath(xs: readonly number[], ys: readonly number[]): string {
  return xs
    .map((x, i) => `${i === 0 ? "M" : "L"} ${round(x)} ${round(ys[i] ?? 0)}`)
    .join(" ");
}

/**
 * Indices at which to print axis labels: the first, the last, and every `step`-th in between.
 * A regular label closer than half a step to the last one is dropped, so labels never collide.
 */
export function labelIndices(count: number, maxLabels: number): number[] {
  if (count <= 0) return [];
  if (count <= maxLabels) return Array.from({ length: count }, (_, i) => i);
  const step = Math.ceil((count - 1) / (maxLabels - 1));
  const indices = Array.from({ length: Math.floor((count - 1) / step) + 1 }, (_, i) => i * step);
  const last = indices[indices.length - 1] ?? 0;
  if (last === count - 1) return indices;
  const kept = count - 1 - last < step / 2 ? indices.slice(0, -1) : indices;
  return [...kept, count - 1];
}

const round = (value: number) => Math.round(value * 100) / 100;
