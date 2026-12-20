/**
 * Explorer 2 (projections and head splitting): X [3 × 4] and packed Wq, Wk, Wv [4 × 4] for two heads
 * of width 2. The packed product comes from linearProjection, the split from splitHeads, and each
 * head's independent projection from headWeights + linearProjection, all in lib/attention, so the
 * equivalence shown is computed, not asserted.
 */
import { PROJECTION_PRESETS, copyMatrix, identity } from "../../../content/experiments/multi-head-attention/presets";
import { productTerms, runningSums } from "../../../content/multi-head-attention/derived";
import { headWeights, splitHeads } from "../../../lib/attention/multi-head";
import { linearProjection } from "../../../lib/attention/projection";
import { clampIndex, compute, editCell, type Computed } from "../self-attention/matrix-edit";

export const PROJECTION_HEADS = 2;
export const PROJECTION_D_MODEL = 4;
export const PROJECTION_D_K = PROJECTION_D_MODEL / PROJECTION_HEADS;

export type ProjectionTarget = "query" | "key" | "value";
export const PROJECTION_TARGETS: readonly { value: ProjectionTarget; label: string; weight: "wq" | "wk" | "wv"; output: string }[] = [
  { value: "query", label: "Queries Q", weight: "wq", output: "Q" },
  { value: "key", label: "Keys K", weight: "wk", output: "K" },
  { value: "value", label: "Values V", weight: "wv", output: "V" },
];

export interface ProjectionState {
  x: number[][];
  wq: number[][];
  wk: number[][];
  wv: number[][];
  target: ProjectionTarget;
  /** The highlighted cell of the packed output: token row and packed column. */
  token: number;
  column: number;
  preset: string | null;
}

export type ProjectionAction =
  | { type: "editX"; row: number; column: number; raw: string }
  | { type: "editW"; row: number; column: number; raw: string }
  | { type: "setTarget"; target: ProjectionTarget }
  | { type: "selectCell"; token: number; column: number }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

function fromPreset(id: string): ProjectionState | null {
  const preset = PROJECTION_PRESETS.find((candidate) => candidate.id === id);
  if (!preset) return null;
  return { x: copyMatrix(preset.x), wq: copyMatrix(preset.wq), wk: copyMatrix(preset.wk), wv: copyMatrix(preset.wv), target: "key", token: 0, column: 2, preset: id };
}

export const INITIAL_PROJECTION_STATE: ProjectionState = fromPreset("halves") ?? {
  x: identity(3).map((row) => [...row, 0]),
  wq: identity(4),
  wk: identity(4),
  wv: identity(4),
  target: "key",
  token: 0,
  column: 2,
  preset: null,
};

const weightKey = (target: ProjectionTarget) => PROJECTION_TARGETS.find((t) => t.value === target)?.weight ?? "wq";

export function projectionReducer(state: ProjectionState, action: ProjectionAction): ProjectionState {
  switch (action.type) {
    case "editX": {
      const x = editCell(state.x, action.row, action.column, action.raw);
      return x ? { ...state, x, preset: null } : state;
    }
    case "editW": {
      const key = weightKey(state.target);
      const w = editCell(state[key], action.row, action.column, action.raw);
      return w ? { ...state, [key]: w, preset: null } : state;
    }
    case "setTarget":
      return PROJECTION_TARGETS.some((t) => t.value === action.target) && action.target !== state.target ? { ...state, target: action.target } : state;
    case "selectCell":
      return { ...state, token: clampIndex(action.token, state.x.length), column: clampIndex(action.column, PROJECTION_D_MODEL) };
    case "loadPreset":
      return fromPreset(action.id) ?? state;
    case "reset":
      return INITIAL_PROJECTION_STATE;
  }
}

export interface ProjectionView {
  weight: number[][];
  /** X·W: every head's columns at once, [3 × h·d_k]. */
  packed: number[][];
  /** splitHeads(packed): h × [3 × d_k]. */
  split: number[][][];
  /** Each head's own weights W_i (cut from the packed matrix) and X·W_i computed separately. */
  headWeights: number[][][];
  independent: number[][][];
  /** Largest |split − independent| over every head and cell: 0 when the two routes agree. */
  largestDifference: number;
  /** The selected cell: which head owns it, its column inside that head, and the terms x_k · W[k][column]. */
  cell: { head: number; headColumn: number; terms: number[]; running: number[]; value: number };
}

export function projectionView(state: ProjectionState): Computed<ProjectionView> {
  return compute(() => {
    const key = weightKey(state.target);
    const weight = state[key];
    const packed = linearProjection(state.x, weight);
    const split = splitHeads(packed, PROJECTION_HEADS);
    const all = { wq: state.wq, wk: state.wk, wv: state.wv, wo: identity(PROJECTION_D_MODEL) };
    const config = { dModel: PROJECTION_D_MODEL, heads: PROJECTION_HEADS };
    const perHead = Array.from({ length: PROJECTION_HEADS }, (_, head) => headWeights(all, config, head)[key]);
    const independent = perHead.map((w) => linearProjection(state.x, w));
    const largestDifference = Math.max(...split.flatMap((part, head) => part.flatMap((row, r) => row.map((value, c) => Math.abs(value - (independent[head]?.[r]?.[c] ?? Number.NaN))))));
    const token = clampIndex(state.token, state.x.length);
    const column = clampIndex(state.column, PROJECTION_D_MODEL);
    const terms = productTerms(state.x, weight)[token]?.[column] ?? [];
    return {
      weight,
      packed,
      split,
      headWeights: perHead.map((w) => w.map((row) => [...row])),
      independent,
      largestDifference,
      cell: { head: Math.floor(column / PROJECTION_D_K), headColumn: column % PROJECTION_D_K, terms, running: runningSums(terms), value: packed[token]?.[column] ?? 0 },
    };
  });
}
