/**
 * Embedding-table helpers for the Experiment: sizes, memory, editing and generated values.
 */
import type { Matrix } from "./vector-math";

/** Bytes per stored number for common formats. */
export const BYTES_PER_VALUE = { fp32: 4, fp16: 2 } as const;

/** Largest absolute value a learner can type into a cell; keeps the matrix readable. */
export const CELL_LIMIT = 9.99;

function assertSize(v: number, d: number): void {
  if (!Number.isInteger(v) || !Number.isInteger(d) || v < 1 || d < 1) {
    throw new RangeError(`Table size must be positive whole numbers, got ${v} × ${d}`);
  }
}

/** Number of learned values in a V × d table. */
export function parameterCount(v: number, d: number): number {
  assertSize(v, d);
  return v * d;
}

export function memoryBytes(v: number, d: number, bytesPerValue: number): number {
  return parameterCount(v, d) * bytesPerValue;
}

/** Decimal units (1 kB = 1,000 bytes), as storage is usually quoted. */
export function formatBytes(bytes: number): string {
  const units = [
    { size: 1e9, unit: "GB" },
    { size: 1e6, unit: "MB" },
    { size: 1e3, unit: "kB" },
  ];
  const match = units.find((entry) => bytes >= entry.size);
  return match ? `${(bytes / match.size).toFixed(1)} ${match.unit}` : `${bytes} bytes`;
}

export function clampInteger(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, Math.round(value)));
}

/**
 * Parses a typed cell value. Accepts a typographic minus (−) as well as "-".
 * Returns null for anything that is not a finite number, so a half-typed "-" is ignored.
 * Values are clamped to ±limit (default CELL_LIMIT).
 */
export function parseCellValue(raw: string, limit: number = CELL_LIMIT): number | null {
  const text = raw.trim().replace("−", "-");
  if (!/^-?(\d+\.?\d*|\.\d+)$/.test(text)) return null;
  const value = Number(text);
  return Number.isFinite(value) ? Math.min(limit, Math.max(-limit, value)) : null;
}

/** A copy of `table` with one cell changed. Throws for a cell outside the table. */
export function setCell(table: Matrix, row: number, column: number, value: number): number[][] {
  const width = table[0]?.length ?? 0;
  if (!Number.isInteger(row) || row < 0 || row >= table.length || !Number.isInteger(column) || column < 0 || column >= width) {
    throw new RangeError(`Cell (${row}, ${column}) is outside a ${table.length} × ${width} table`);
  }
  if (!Number.isFinite(value)) throw new RangeError("Cell values must be finite numbers");
  return table.map((cells, r) => (r === row ? cells.map((cell, c) => (c === column ? value : cell)) : [...cells]));
}

/** mulberry32: a small deterministic PRNG, so the server and browser render identical numbers. */
function random(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * A V × d table of repeatable illustrative values in [−0.5, 0.5], rounded to 2 decimals.
 * Only the shape is meaningful; the values stand in for a freshly initialised table.
 */
export function seededTable(v: number, d: number, seed = 1): number[][] {
  assertSize(v, d);
  const next = random(seed);
  return Array.from({ length: v }, () =>
    Array.from({ length: d }, () => {
      const value = Math.round((next() - 0.5) * 100) / 100;
      return value === 0 ? 0 : value; // never -0
    }),
  );
}

/**
 * Resizes `base` to V × d. Cells inside the original block keep their values; new cells are
 * filled from seededTable, standing in for freshly initialised rows and columns.
 * Also reports which cells came from `base`, so the UI can tell them apart.
 */
export function resizeTable(base: Matrix, v: number, d: number, seed = 1): { values: number[][]; fromBase: boolean[][] } {
  const fill = seededTable(v, d, seed);
  const fromBase = fill.map((cells, r) => cells.map((_, c) => base[r]?.[c] !== undefined));
  const values = fill.map((cells, r) => cells.map((cell, c) => base[r]?.[c] ?? cell));
  return { values, fromBase };
}
