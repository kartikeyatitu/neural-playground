/**
 * Colours of the Multi-Head Attention figures. Every figure uses the same colour for the same
 * thing: head 1 is always amber, head 2 always pink; Q, K and V keep the sky / emerald / violet of
 * the Self-Attention figures (ROLE_STYLE); each tensor dimension has its own colour. Colour is never
 * the only cue: heads are also named in text, and dimensions are written out.
 */

export interface HeadStyle {
  name: string;
  hex: string;
  text: string;
  border: string;
  fill: string;
}

export const HEAD_STYLES: readonly HeadStyle[] = [
  { name: "Head 1", hex: "#fbbf24", text: "text-amber-300", border: "border-amber-400", fill: "bg-amber-400/15" },
  { name: "Head 2", hex: "#f472b6", text: "text-pink-300", border: "border-pink-400", fill: "bg-pink-400/15" },
  { name: "Head 3", hex: "#a3e635", text: "text-lime-300", border: "border-lime-400", fill: "bg-lime-400/15" },
  { name: "Head 4", hex: "#fb923c", text: "text-orange-300", border: "border-orange-400", fill: "bg-orange-400/15" },
  { name: "Head 5", hex: "#e879f9", text: "text-fuchsia-300", border: "border-fuchsia-400", fill: "bg-fuchsia-400/15" },
  { name: "Head 6", hex: "#f87171", text: "text-red-300", border: "border-red-400", fill: "bg-red-400/15" },
  { name: "Head 7", hex: "#fde047", text: "text-yellow-200", border: "border-yellow-300", fill: "bg-yellow-300/15" },
  { name: "Head 8", hex: "#e2e8f0", text: "text-slate-200", border: "border-slate-300", fill: "bg-slate-300/15" },
];

export const headStyle = (head: number): HeadStyle => HEAD_STYLES[head % HEAD_STYLES.length] ?? (HEAD_STYLES[0] as HeadStyle);

/** Colours of the tensor dimensions, used in shapes such as [n × d_model]. */
export const DIMENSION_STYLES = {
  n: { label: "n", meaning: "tokens in the sequence", hex: "#cbd5e1", text: "text-slate-300" },
  dModel: { label: "d_model", meaning: "model width", hex: "#60a5fa", text: "text-blue-400" },
  heads: { label: "h", meaning: "number of heads", hex: "#fbbf24", text: "text-amber-300" },
  dK: { label: "d_k", meaning: "query/key width per head", hex: "#2dd4bf", text: "text-teal-300" },
  dV: { label: "d_v", meaning: "value width per head", hex: "#a78bfa", text: "text-violet-300" },
} as const;

export type DimensionName = keyof typeof DIMENSION_STYLES;

/** A hex colour at the given opacity, for SVG fills and heatmap cells. */
export function tint(hex: string, alpha: number): string {
  const value = Number.parseInt(hex.slice(1), 16);
  const clamped = Math.min(1, Math.max(0, alpha));
  return `rgba(${(value >> 16) & 255}, ${(value >> 8) & 255}, ${value & 255}, ${clamped.toFixed(3)})`;
}

/** Heatmap background for a weight in [0, 1], in a head's colour. */
export const weightFill = (hex: string, weight: number) => tint(hex, 0.08 + 0.8 * weight);
