/**
 * Explorer 3 (scaling and softmax): raw scores → × scale → softmax per row, with every
 * intermediate value for one row. Scaling and softmax come from lib/attention.
 */
import { SOFTMAX_PRESETS } from "../../../content/experiments/self-attention/presets";
import { defaultAttentionScale, multiplyScores } from "../../../lib/attention/scores";
import { softmaxRows, softmaxWorking, type SoftmaxWorking } from "../../../lib/attention/softmax";
import { SCORE_LIMIT, clampIndex, compute, editCell, ranking, type Computed } from "./matrix-edit";

export const DEFAULT_SOFTMAX_PRESET = "lesson";
/** dₖ choices: small ones for the lesson, large ones to show why scaling matters. */
export const KEY_DIMENSIONS = [1, 2, 4, 16, 64, 256] as const;
/** A custom multiplier on the slider: 0.05 … 3. */
export const CUSTOM_SCALE_RANGE = { min: 0.05, max: 3, step: 0.05 } as const;

export interface SoftmaxState {
  scores: number[][];
  /** "dk": scale = 1/√dₖ (the standard). "custom": any multiplier, to explore sharpness. */
  scaleMode: "dk" | "custom";
  dK: number;
  custom: number;
  row: number;
  preset: string | null;
}

export type SoftmaxAction =
  | { type: "setScore"; row: number; column: number; raw: string }
  | { type: "setScaleMode"; mode: "dk" | "custom" }
  | { type: "setDK"; dK: number }
  | { type: "setCustom"; value: number }
  | { type: "selectRow"; row: number }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

function fromPreset(id: string): SoftmaxState | null {
  const preset = SOFTMAX_PRESETS.find((candidate) => candidate.id === id);
  if (!preset) return null;
  return { scores: preset.scores.map((row) => [...row]), scaleMode: "dk", dK: preset.dK, custom: 1, row: 0, preset: id };
}

export const INITIAL_SOFTMAX_STATE: SoftmaxState = fromPreset(DEFAULT_SOFTMAX_PRESET) ?? { scores: [[0]], scaleMode: "dk", dK: 1, custom: 1, row: 0, preset: null };

export function softmaxReducer(state: SoftmaxState, action: SoftmaxAction): SoftmaxState {
  switch (action.type) {
    case "setScore": {
      const next = editCell(state.scores, action.row, action.column, action.raw, SCORE_LIMIT);
      return next ? { ...state, scores: next, preset: null } : state;
    }
    case "setScaleMode":
      return action.mode === "dk" || action.mode === "custom" ? { ...state, scaleMode: action.mode } : state;
    case "setDK":
      return (KEY_DIMENSIONS as readonly number[]).includes(action.dK) ? { ...state, dK: action.dK, scaleMode: "dk" } : state;
    case "setCustom": {
      if (!Number.isFinite(action.value)) return state;
      const { min, max, step } = CUSTOM_SCALE_RANGE;
      const value = Math.round(Math.min(max, Math.max(min, action.value)) / step) * step;
      return { ...state, custom: Number(value.toFixed(2)), scaleMode: "custom" };
    }
    case "selectRow":
      return Number.isInteger(action.row) && action.row >= 0 && action.row < state.scores.length ? { ...state, row: action.row } : state;
    case "loadPreset":
      return fromPreset(action.id) ?? state;
    case "reset":
      return INITIAL_SOFTMAX_STATE;
  }
}

export interface SoftmaxView {
  scale: number;
  scaled: number[][];
  /** softmax of every row of the scaled scores: the attention weights. */
  weights: number[][];
  /** softmax of the raw scores (scale 1), for comparison. */
  unscaledWeights: number[][];
  /** Every step for the selected row. */
  working: SoftmaxWorking;
  /** exp of the selected scaled row without subtracting the maximum: may overflow to ∞. */
  naiveExponentials: number[];
  /** Whether scaling kept the order of the selected row's keys (it always should for scale > 0). */
  orderKept: boolean;
  /** The selected row's key order, highest score first. */
  order: number[];
}

export function softmaxView(state: SoftmaxState): Computed<SoftmaxView> {
  return compute(() => {
    const scale = state.scaleMode === "dk" ? defaultAttentionScale(state.dK) : state.custom;
    const scaled = multiplyScores(state.scores, scale);
    const row = clampIndex(state.row, scaled.length);
    const scaledRow = scaled[row] ?? [];
    const rawOrder = ranking(state.scores[row] ?? []);
    const scaledOrder = ranking(scaledRow);
    return {
      scale,
      scaled,
      weights: softmaxRows(scaled),
      unscaledWeights: softmaxRows(state.scores),
      working: softmaxWorking(scaledRow),
      naiveExponentials: scaledRow.map((value) => Math.exp(value)),
      orderKept: rawOrder.every((index, i) => index === scaledOrder[i]),
      order: scaledOrder,
    };
  });
}
