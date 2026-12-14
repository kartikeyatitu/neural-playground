import { parseCellValue } from "../../../../lib/embeddings/table";

/**
 * Whether a NumberField should keep showing what the learner typed: while it is half-typed
 * ("-", ".") or still equals the stored value. If the value changed some other way (a preset,
 * a reset, clamping), the stored value wins, so the field never shows a stale number.
 */
export function showsDraft(draft: string | null, value: number): draft is string {
  if (draft === null) return false;
  const typed = parseCellValue(draft, Number.POSITIVE_INFINITY);
  return typed === null || typed === value;
}
