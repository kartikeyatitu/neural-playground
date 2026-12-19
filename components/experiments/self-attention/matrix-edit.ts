/**
 * Small pure helpers shared by the Self-Attention Lab's state modules: editing and resizing
 * matrices, labels, and turning library errors into messages. No attention maths lives here;
 * that is all in lib/attention.
 */
import { AttentionError } from "../../../lib/attention/errors";
import { parseCellValue, setCell } from "../../../lib/embeddings/table";

type Rows = readonly (readonly number[])[];

/** Largest absolute value a learner can type into a weight or input cell. */
export const CELL_LIMIT = 9.99;
/** Raw scores may be typed much larger, to show softmax overflow. */
export const SCORE_LIMIT = 5000;

/** The matrix with one cell replaced by the typed value, or null if the text is not a number yet or nothing changes. */
export function editCell(matrix: Rows, row: number, column: number, raw: string, limit = CELL_LIMIT): number[][] | null {
  const value = parseCellValue(raw, limit);
  const current = matrix[row]?.[column];
  if (value === null || current === undefined || current === value) return null;
  return setCell(matrix, row, column, value);
}

/** The vector with one entry replaced, or null (same rules as editCell). */
export function editEntry(vector: readonly number[], index: number, raw: string, limit = CELL_LIMIT): number[] | null {
  const value = parseCellValue(raw, limit);
  const current = vector[index];
  if (value === null || current === undefined || current === value) return null;
  return vector.map((entry, i) => (i === index ? value : entry));
}

/** A rows × columns matrix keeping existing values, filling new cells from `fill` (or 0). */
export function resizeMatrix(matrix: Rows, rows: number, columns: number, fill: Rows = []): number[][] {
  return Array.from({ length: rows }, (_, r) => Array.from({ length: columns }, (_, c) => matrix[r]?.[c] ?? fill[r]?.[c] ?? 0));
}

/** A vector of `length` entries keeping existing values, filling new ones with `fill`. */
export function resizeVector<T>(vector: readonly T[], length: number, fill: T): T[] {
  return Array.from({ length }, (_, i) => vector[i] ?? fill);
}

const SUBSCRIPTS = ["₀", "₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉"];
/** “t₀”, “t₁”, …: neutral token labels, as in the lesson. */
export function tokenLabels(count: number, prefix = "t"): string[] {
  return Array.from({ length: count }, (_, i) => `${prefix}${String(i)
    .split("")
    .map((digit) => SUBSCRIPTS[Number(digit)] ?? digit)
    .join("")}`);
}

/** “c0”, “c1”, …: column labels. */
export function columnLabels(count: number, prefix = "c"): string[] {
  return Array.from({ length: count }, (_, i) => `${prefix}${i}`);
}

/** Clamp an index into [0, length − 1]. */
export function clampIndex(index: number, length: number): number {
  if (!Number.isFinite(index) || length < 1) return 0;
  return Math.min(length - 1, Math.max(0, Math.round(index)));
}

export type Computed<T> = { ok: true; value: T } | { ok: false; message: string };

/** Runs a calculation, turning an AttentionError into a message for the learner. Other errors are real bugs and are rethrown. */
export function compute<T>(calculate: () => T): Computed<T> {
  try {
    return { ok: true, value: calculate() };
  } catch (error) {
    if (error instanceof AttentionError) return { ok: false, message: error.message };
    throw error;
  }
}

/** Key indices ordered from highest to lowest value (ties keep their order). */
export function ranking(values: readonly number[]): number[] {
  return values
    .map((value, index) => ({ value, index }))
    .sort((a, b) => b.value - a.value || a.index - b.index)
    .map((entry) => entry.index);
}
