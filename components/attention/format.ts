import { formatNumber } from "@/lib/embeddings/vector-math";

/** A matrix entry for display: fixed decimals with a true minus sign; −Infinity (a masked score) as “−∞”. */
export function formatCell(value: number, digits = 2): string {
  if (value === -Infinity) return "−∞";
  if (value === Infinity) return "+∞";
  return formatNumber(value, digits);
}

/** “[3 × 4]” for a matrix with 3 rows and 4 columns. */
export function shapeLabel(values: readonly (readonly number[])[]): string {
  return `[${values.length} × ${values[0]?.length ?? 0}]`;
}

/** A weight in [0, 1] as a whole percentage, e.g. 0.5741 → “57%”. */
export function percent(weight: number): string {
  return `${Math.round(weight * 100)}%`;
}

/** Colour and label for each projection role, so Q, K and V read the same everywhere. */
export const ROLE_STYLE = {
  query: { label: "Query", text: "text-sky-300", border: "border-sky-400" },
  key: { label: "Key", text: "text-emerald-300", border: "border-emerald-400" },
  value: { label: "Value", text: "text-violet-300", border: "border-violet-400" },
  neutral: { label: "", text: "text-fg", border: "border-line" },
} as const;

export type Role = keyof typeof ROLE_STYLE;
