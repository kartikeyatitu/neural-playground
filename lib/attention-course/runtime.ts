/**
 * Parsing and formatting for the Self-Attention course's runners. Typed text is read token by
 * token into numbers and booleans; nothing is ever evaluated as code.
 */
import { AttentionError } from "../attention/errors";
import type { RunnerOutput } from "../course/course-tests";

/** Largest matrix a runner accepts, so every value can be printed. */
export const MAX_RUNNER_ROWS = 8;
export const MAX_RUNNER_COLUMNS = 8;

const NUMBER = /^[-−]?(\d+\.?\d*|\.\d+)(e[-−+]?\d+)?$/i;

/**
 * One number as typed. Accepts decimals and exponents, “−” as minus, and the words “-inf”, “inf”
 * and “nan”, so a runner can show what the library does with them.
 */
export function parseNumber(text: string): number | null {
  const token = text.trim().replace(/−/g, "-");
  if (/^-(inf|infinity|∞)$/i.test(token)) return -Infinity;
  if (/^\+?(inf|infinity|∞)$/i.test(token)) return Infinity;
  if (/^nan$/i.test(token)) return Number.NaN;
  return NUMBER.test(token) ? Number(token) : null;
}

export type Parsed<T> = { ok: true; value: T } | { ok: false; message: string };

/** “1, 0, 2” or “[1 0 2]” → [1, 0, 2]. */
export function parseRow(text: string, name = "The row"): Parsed<number[]> {
  const pieces = text
    .trim()
    .replace(/^\[|\]$/g, "")
    .split(/[\s,]+/)
    .filter((piece) => piece !== "");
  if (pieces.length === 0) return { ok: false, message: `${name} needs at least one number.` };
  if (pieces.length > MAX_RUNNER_COLUMNS) return { ok: false, message: `${name}: use at most ${MAX_RUNNER_COLUMNS} numbers here.` };
  const values: number[] = [];
  for (const piece of pieces) {
    const value = parseNumber(piece);
    if (value === null) return { ok: false, message: `${name}: “${piece}” is not a number.` };
    values.push(value);
  }
  return { ok: true, value: values };
}

/** Rows separated by “;” or new lines: “1 0 1; 0 2 0” → [[1, 0, 1], [0, 2, 0]]. Rows may differ in length (the library checks that). */
export function parseMatrix(text: string, name = "The matrix"): Parsed<number[][]> {
  const rows = text
    .split(/[;\n]/)
    .map((row) => row.trim())
    .filter((row) => row !== "");
  if (rows.length === 0) return { ok: false, message: `${name} needs at least one row.` };
  if (rows.length > MAX_RUNNER_ROWS) return { ok: false, message: `${name}: use at most ${MAX_RUNNER_ROWS} rows here.` };
  const matrix: number[][] = [];
  for (const [i, row] of rows.entries()) {
    const parsed = parseRow(row, `${name}, row ${i}`);
    if (!parsed.ok) return parsed;
    matrix.push(parsed.value);
  }
  return { ok: true, value: matrix };
}

/** “1 1 0” or “true true false” → [true, true, false]. */
export function parseFlags(text: string, name = "The flags"): Parsed<boolean[]> {
  const pieces = text.trim().split(/[\s,]+/).filter((piece) => piece !== "");
  if (pieces.length === 0) return { ok: false, message: `${name} needs at least one entry.` };
  if (pieces.length > MAX_RUNNER_COLUMNS) return { ok: false, message: `${name}: use at most ${MAX_RUNNER_COLUMNS} entries here.` };
  const flags: boolean[] = [];
  for (const piece of pieces) {
    if (/^(1|true|t|yes)$/i.test(piece)) flags.push(true);
    else if (/^(0|false|f|no)$/i.test(piece)) flags.push(false);
    else return { ok: false, message: `${name}: “${piece}” is not 1/0 or true/false.` };
  }
  return { ok: true, value: flags };
}

/** A whole number from min to max, or null. */
export function parseWhole(text: string, min: number, max: number): number | null {
  if (!/^\s*\d+\s*$/.test(text)) return null;
  const value = Number(text);
  return value >= min && value <= max ? value : null;
}

/** A number for display: up to 4 decimals, a true minus sign, −∞ for minus infinity. */
export function num(value: number): string {
  if (Number.isNaN(value)) return "NaN";
  if (value === Infinity) return "+∞";
  if (value === -Infinity) return "−∞";
  const text = String(Math.round(value * 10_000) / 10_000);
  return (text === "-0" ? "0" : text).replace("-", "−");
}

export const row = (values: readonly number[]) => `[${values.map(num).join(", ")}]`;
export const matrix = (values: readonly (readonly number[])[]) => values.map(row).join("  ");
export const shape = (values: readonly (readonly unknown[])[]) => `[${values.length} × ${values[0]?.length ?? 0}]`;
export const flags = (values: readonly (readonly boolean[])[]) => values.map((r) => r.map((ok) => (ok ? "✓" : "✗")).join(" ")).join("  ");

/** A runner failure caused by the library refusing the input: shown as a result, not a crash. */
export function refused(error: unknown, rows: { label: string; value: string }[] = []): RunnerOutput {
  if (!(error instanceof AttentionError)) throw error;
  return { ok: true, rows: [...rows, { label: "refused", value: `✗ ${error.problem}: ${error.message}` }] };
}
