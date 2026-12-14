import { DEFAULT_LOOKUP_TEXT } from "../../../content/experiments/embeddings/presets";
import { EXAMPLE_EMBEDDINGS } from "../../../content/embeddings/example-data";
import { MAX_LOOKUP_INPUT } from "../../../lib/embeddings/lookup";
import { clampInteger, parseCellValue, setCell } from "../../../lib/embeddings/table";
import type { Matrix } from "../../../lib/embeddings/vector-math";

/**
 * The Embeddings lab's interaction state as pure reducers, so every interaction is
 * unit-tested without a browser. One reducer per concern; the lab holds all three so
 * switching explorers keeps each one's state.
 */

// ── Shared embedding table ───────────────────────────────────────────────────

export interface TableState {
  values: Matrix;
}

export type TableAction = { type: "editCell"; row: number; column: number; raw: string } | { type: "resetTable" };

export const INITIAL_TABLE_STATE: TableState = { values: EXAMPLE_EMBEDDINGS };

export function tableReducer(state: TableState, action: TableAction): TableState {
  switch (action.type) {
    case "editCell": {
      const value = parseCellValue(action.raw);
      // Half-typed or invalid input ("-", "", "abc") leaves the table unchanged.
      if (value === null) return state;
      const row = state.values[action.row];
      if (!row || action.column < 0 || action.column >= row.length) return state;
      if (row[action.column] === value) return state;
      return { values: setCell(state.values, action.row, action.column, value) };
    }
    case "resetTable":
      return INITIAL_TABLE_STATE;
  }
}

export const isTableEdited = (state: TableState) => state.values !== INITIAL_TABLE_STATE.values;

// ── Lookup explorer ──────────────────────────────────────────────────────────

/** What the learner has selected: a position in the sentence, or a row of the matrix. */
export type LookupSelection = { kind: "position"; position: number } | { kind: "row"; id: number } | null;

export interface LookupState {
  text: string;
  selection: LookupSelection;
}

export type LookupAction =
  | { type: "setText"; text: string }
  | { type: "selectPosition"; position: number }
  | { type: "selectRow"; id: number }
  | { type: "clearSelection" };

/** Starts with the second token (“cat”) selected, so the first view already shows a lookup. */
export const INITIAL_LOOKUP_STATE: LookupState = {
  text: DEFAULT_LOOKUP_TEXT,
  selection: { kind: "position", position: 1 },
};

export function lookupReducer(state: LookupState, action: LookupAction): LookupState {
  switch (action.type) {
    case "setText":
      // New text means new positions, so an old selection would point at the wrong token.
      return { text: action.text.slice(0, MAX_LOOKUP_INPUT), selection: null };
    case "selectPosition":
      if (!Number.isInteger(action.position) || action.position < 0) return state;
      return state.selection?.kind === "position" && state.selection.position === action.position
        ? { ...state, selection: null }
        : { ...state, selection: { kind: "position", position: action.position } };
    case "selectRow":
      if (!Number.isInteger(action.id) || action.id < 0) return state;
      return state.selection?.kind === "row" && state.selection.id === action.id
        ? { ...state, selection: null }
        : { ...state, selection: { kind: "row", id: action.id } };
    case "clearSelection":
      return { ...state, selection: null };
  }
}

/** The row the selection points at, given the current token IDs (null if none or unknown token). */
export function selectedRowId(selection: LookupSelection, ids: readonly (number | null)[]): number | null {
  if (!selection) return null;
  if (selection.kind === "row") return selection.id;
  return ids[selection.position] ?? null;
}

// ── Dimension explorer ───────────────────────────────────────────────────────

/** Limits that keep every cell of the drawn matrix readable. */
export const DIMENSION_LIMITS = { v: { min: 2, max: 12 }, d: { min: 2, max: 16 } } as const;

export interface DimensionState {
  v: number;
  d: number;
}

export type DimensionAction = { type: "setV"; value: number } | { type: "setD"; value: number };

export const INITIAL_DIMENSION_STATE: DimensionState = { v: 7, d: 4 };

export function dimensionReducer(state: DimensionState, action: DimensionAction): DimensionState {
  switch (action.type) {
    case "setV":
      return { ...state, v: clampInteger(action.value, DIMENSION_LIMITS.v.min, DIMENSION_LIMITS.v.max) };
    case "setD":
      return { ...state, d: clampInteger(action.value, DIMENSION_LIMITS.d.min, DIMENSION_LIMITS.d.max) };
  }
}
