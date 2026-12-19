/**
 * Explorer 1 (Q/K/V projections) as a pure reducer plus a view function. The view calls
 * createQueryKeyValue from lib/attention; nothing is multiplied here.
 */
import { PROJECTION_PRESETS } from "../../../content/experiments/self-attention/presets";
import { createQueryKeyValue } from "../../../lib/attention/projection";
import type { QueryKeyValue } from "../../../lib/attention/types";
import { clampIndex, compute, editCell, editEntry, resizeMatrix, resizeVector, type Computed } from "./matrix-edit";

export const DEFAULT_PROJECTION_PRESET = "lesson";
export const TOKEN_COUNTS = [1, 2, 3, 4, 5] as const;
export const WIDTHS = [1, 2, 3, 4] as const;

export type ProjectionMatrix = "x" | "wq" | "wk" | "wv";
export type ProjectionBias = "bq" | "bk" | "bv";
export type Role = "query" | "key" | "value";

export interface ProjectionState {
  x: number[][];
  wq: number[][];
  wk: number[][];
  wv: number[][];
  bq: number[];
  bk: number[];
  bv: number[];
  /** Whether the biases are added (shown and editable only when on). */
  bias: boolean;
  /** The output cell worked out step by step. */
  target: Role;
  row: number;
  column: number;
  preset: string | null;
}

export type ProjectionAction =
  | { type: "setCell"; matrix: ProjectionMatrix; row: number; column: number; raw: string }
  | { type: "setBias"; vector: ProjectionBias; index: number; raw: string }
  | { type: "setSize"; n?: number; dModel?: number; dK?: number; dV?: number }
  | { type: "toggleBias" }
  | { type: "select"; target: Role; row: number; column: number }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

function fromPreset(id: string): ProjectionState | null {
  const preset = PROJECTION_PRESETS.find((candidate) => candidate.id === id);
  if (!preset) return null;
  const copy = (rows: readonly (readonly number[])[]) => rows.map((row) => [...row]);
  return {
    x: copy(preset.x),
    wq: copy(preset.wq),
    wk: copy(preset.wk),
    wv: copy(preset.wv),
    bq: Array.from({ length: preset.wq[0]?.length ?? 0 }, () => 0),
    bk: Array.from({ length: preset.wk[0]?.length ?? 0 }, () => 0),
    bv: Array.from({ length: preset.wv[0]?.length ?? 0 }, () => 0),
    bias: false,
    target: "query",
    row: Math.min(1, preset.x.length - 1),
    column: 0,
    preset: id,
  };
}

export const INITIAL_PROJECTION_STATE: ProjectionState = fromPreset(DEFAULT_PROJECTION_PRESET) ?? {
  x: [[1]],
  wq: [[1]],
  wk: [[1]],
  wv: [[1]],
  bq: [0],
  bk: [0],
  bv: [0],
  bias: false,
  target: "query",
  row: 0,
  column: 0,
  preset: null,
};

export const sizesOf = (state: ProjectionState) => ({
  n: state.x.length,
  dModel: state.x[0]?.length ?? 0,
  dK: state.wq[0]?.length ?? 0,
  dV: state.wv[0]?.length ?? 0,
});

const widthOf = (state: ProjectionState, target: Role) => (target === "value" ? sizesOf(state).dV : sizesOf(state).dK);
const allowed = (value: number | undefined, options: readonly number[]) => (value !== undefined && options.includes(value) ? value : undefined);

export function projectionReducer(state: ProjectionState, action: ProjectionAction): ProjectionState {
  switch (action.type) {
    case "setCell": {
      const next = editCell(state[action.matrix], action.row, action.column, action.raw);
      return next ? { ...state, [action.matrix]: next, preset: null } : state;
    }
    case "setBias": {
      if (!state.bias) return state;
      const next = editEntry(state[action.vector], action.index, action.raw);
      return next ? { ...state, [action.vector]: next, preset: null } : state;
    }
    case "setSize": {
      const current = sizesOf(state);
      const n = allowed(action.n, TOKEN_COUNTS) ?? current.n;
      const dModel = allowed(action.dModel, WIDTHS) ?? current.dModel;
      const dK = allowed(action.dK, WIDTHS) ?? current.dK;
      const dV = allowed(action.dV, WIDTHS) ?? current.dV;
      if (n === current.n && dModel === current.dModel && dK === current.dK && dV === current.dV) return state;
      const next: ProjectionState = {
        ...state,
        x: resizeMatrix(state.x, n, dModel),
        wq: resizeMatrix(state.wq, dModel, dK),
        wk: resizeMatrix(state.wk, dModel, dK),
        wv: resizeMatrix(state.wv, dModel, dV),
        bq: resizeVector(state.bq, dK, 0),
        bk: resizeVector(state.bk, dK, 0),
        bv: resizeVector(state.bv, dV, 0),
        preset: null,
      };
      return { ...next, row: clampIndex(state.row, n), column: clampIndex(state.column, widthOf(next, state.target)) };
    }
    case "toggleBias":
      return { ...state, bias: !state.bias, preset: null };
    case "select": {
      const { n } = sizesOf(state);
      const width = widthOf(state, action.target);
      if (!Number.isInteger(action.row) || action.row < 0 || action.row >= n || !Number.isInteger(action.column) || action.column < 0 || action.column >= width) {
        return state;
      }
      return { ...state, target: action.target, row: action.row, column: action.column };
    }
    case "loadPreset":
      return fromPreset(action.id) ?? state;
    case "reset":
      return INITIAL_PROJECTION_STATE;
  }
}

export interface ProjectionWorking {
  target: Role;
  row: number;
  column: number;
  /** The input row and the weight column whose dot product gives the cell. */
  inputRow: number[];
  weightColumn: number[];
  /** The bias added to the cell, or null without biases. */
  bias: number | null;
  /** The cell's value, taken from the library's result. */
  result: number;
}

export interface ProjectionView {
  qkv: QueryKeyValue;
  working: ProjectionWorking;
}

const WEIGHT: Record<Role, ProjectionMatrix> = { query: "wq", key: "wk", value: "wv" };
const BIAS: Record<Role, ProjectionBias> = { query: "bq", key: "bk", value: "bv" };

/** Q, K and V from the library, plus the arithmetic behind the selected cell. */
export function projectionView(state: ProjectionState): Computed<ProjectionView> {
  return compute(() => {
    const qkv = createQueryKeyValue(state.x, {
      wq: state.wq,
      wk: state.wk,
      wv: state.wv,
      ...(state.bias ? { bq: state.bq, bk: state.bk, bv: state.bv } : {}),
    });
    const weights = state[WEIGHT[state.target]];
    return {
      qkv,
      working: {
        target: state.target,
        row: state.row,
        column: state.column,
        inputRow: [...(state.x[state.row] ?? [])],
        weightColumn: weights.map((row) => row[state.column] ?? 0),
        bias: state.bias ? (state[BIAS[state.target]][state.column] ?? 0) : null,
        result: qkv[state.target][state.row]?.[state.column] ?? 0,
      },
    };
  });
}
