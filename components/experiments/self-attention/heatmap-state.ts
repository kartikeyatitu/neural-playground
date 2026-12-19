/**
 * Explorer 4 (heatmap and weighted output): the lesson's queries and keys give A; the learner
 * edits V and the sharpness, picks a query, and sees each wⱼ·vⱼ and the output from lib/attention.
 */
import { HEATMAP_KEY, HEATMAP_QUERY, VALUES_PRESETS } from "../../../content/experiments/self-attention/presets";
import { valueContributions } from "../../../lib/attention/aggregation";
import { scaledDotProductAttention } from "../../../lib/attention/scaled-dot-product";
import { defaultAttentionScale } from "../../../lib/attention/scores";
import type { AttentionResult } from "../../../lib/attention/types";
import { clampIndex, compute, editCell, resizeMatrix, type Computed } from "./matrix-edit";

export const DEFAULT_VALUES_PRESET = "lesson";
export const VALUE_WIDTHS = [1, 2, 3, 4] as const;
/** Multiples of the standard 1/√dₖ scale: flatter, standard, sharper weights. */
export const SHARPNESS = [
  { value: 0.25, label: "Flatter (¼ × 1/√dₖ)" },
  { value: 1, label: "Standard (1/√dₖ)" },
  { value: 4, label: "Sharper (4 × 1/√dₖ)" },
] as const;

export interface HeatmapState {
  value: number[][];
  sharpness: number;
  row: number;
  preset: string | null;
}

export type HeatmapAction =
  | { type: "setValue"; row: number; column: number; raw: string }
  | { type: "setWidth"; dV: number }
  | { type: "setSharpness"; value: number }
  | { type: "selectRow"; row: number }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

function fromPreset(id: string): HeatmapState | null {
  const preset = VALUES_PRESETS.find((candidate) => candidate.id === id);
  return preset ? { value: preset.value.map((row) => [...row]), sharpness: 1, row: 0, preset: id } : null;
}

export const INITIAL_HEATMAP_STATE: HeatmapState = fromPreset(DEFAULT_VALUES_PRESET) ?? { value: [[0], [0], [0]], sharpness: 1, row: 0, preset: null };

export function heatmapReducer(state: HeatmapState, action: HeatmapAction): HeatmapState {
  switch (action.type) {
    case "setValue": {
      const next = editCell(state.value, action.row, action.column, action.raw);
      return next ? { ...state, value: next, preset: null } : state;
    }
    case "setWidth":
      if (!(VALUE_WIDTHS as readonly number[]).includes(action.dV) || action.dV === state.value[0]?.length) return state;
      return { ...state, value: resizeMatrix(state.value, state.value.length, action.dV), preset: null };
    case "setSharpness":
      return SHARPNESS.some((option) => option.value === action.value) ? { ...state, sharpness: action.value } : state;
    case "selectRow":
      return Number.isInteger(action.row) && action.row >= 0 && action.row < HEATMAP_QUERY.length ? { ...state, row: action.row } : state;
    case "loadPreset":
      return fromPreset(action.id) ?? state;
    case "reset":
      return INITIAL_HEATMAP_STATE;
  }
}

export interface HeatmapView {
  result: AttentionResult;
  row: number;
  /** wⱼ · vⱼ for the selected query, one row per key. */
  contributions: number[][];
  /** Per value column: the smallest and largest value, and whether the output lies between them. */
  bounds: { min: number; max: number; output: number; inside: boolean }[];
}

export function heatmapView(state: HeatmapState): Computed<HeatmapView> {
  return compute(() => {
    const dK = HEATMAP_QUERY[0]?.length ?? 1;
    const result = scaledDotProductAttention(HEATMAP_QUERY, HEATMAP_KEY, state.value, { scale: state.sharpness * defaultAttentionScale(dK) });
    const row = clampIndex(state.row, result.weights.length);
    const output = result.output[row] ?? [];
    const bounds = output.map((value, c) => {
      const column = state.value.map((v) => v[c] ?? 0);
      const min = Math.min(...column);
      const max = Math.max(...column);
      // A weighted average with non-negative weights summing to 1 lies within the column's range.
      return { min, max, output: value, inside: value >= min - 1e-12 && value <= max + 1e-12 };
    });
    return { result, row, contributions: valueContributions(result.weights[row] ?? [], state.value), bounds };
  });
}
