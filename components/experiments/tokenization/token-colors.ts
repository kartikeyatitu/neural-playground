/**
 * Chip colours for consecutive tokens. Each token gets the next colour in the cycle so
 * neighbours are easy to tell apart. Translucent fills keep them in tune with the dark
 * surfaces; the -200 text shades keep contrast high.
 */
const TOKEN_COLORS = [
  "border-blue-400/40 bg-blue-400/10 text-blue-200",
  "border-emerald-400/40 bg-emerald-400/10 text-emerald-200",
  "border-violet-400/40 bg-violet-400/10 text-violet-200",
  "border-amber-400/40 bg-amber-400/10 text-amber-200",
  "border-cyan-400/40 bg-cyan-400/10 text-cyan-200",
  "border-rose-400/40 bg-rose-400/10 text-rose-200",
] as const;

/** Unknown tokens stand out with a dashed outline instead of a fill. */
export const UNKNOWN_TOKEN_CLASSES = "border-dashed border-amber-300/70 bg-transparent text-amber-200";

export function tokenColorClasses(index: number): string {
  return TOKEN_COLORS[index % TOKEN_COLORS.length] ?? TOKEN_COLORS[0];
}
