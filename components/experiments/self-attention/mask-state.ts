/**
 * Explorer 5 (masks): sequence length 1–8, causal on/off, padding per position, one query row
 * inspected. Masks and attention come from lib/attention; the convention is true = may attend.
 */
import { MASK_PRESETS, SEQUENCE_WEIGHTS, SEQUENCE_X } from "../../../content/experiments/self-attention/presets";
import { createCausalMask, createPaddingMask } from "../../../lib/attention/masks";
import { resolveAttentionMask } from "../../../lib/attention/scaled-dot-product";
import { selfAttention } from "../../../lib/attention/self-attention";
import type { SelfAttentionResult } from "../../../lib/attention/types";
import { clampIndex, compute, resizeVector, type Computed } from "./matrix-edit";

export const DEFAULT_MASK_PRESET = "causal";
export const MIN_LENGTH = 1;
export const MAX_LENGTH = 8;

export interface MaskState {
  n: number;
  causal: boolean;
  /** One flag per position: true = real token, false = padding. */
  padding: boolean[];
  row: number;
  preset: string | null;
}

export type MaskAction =
  | { type: "setLength"; n: number }
  | { type: "setCausal"; causal: boolean }
  | { type: "togglePadding"; index: number }
  | { type: "selectRow"; row: number }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

function fromPreset(id: string): MaskState | null {
  const preset = MASK_PRESETS.find((candidate) => candidate.id === id);
  return preset ? { n: preset.n, causal: preset.causal, padding: [...preset.padding], row: Math.min(1, preset.n - 1), preset: id } : null;
}

export const INITIAL_MASK_STATE: MaskState = fromPreset(DEFAULT_MASK_PRESET) ?? { n: 4, causal: true, padding: [true, true, true, true], row: 0, preset: null };

export function maskReducer(state: MaskState, action: MaskAction): MaskState {
  switch (action.type) {
    case "setLength": {
      if (!Number.isInteger(action.n) || action.n < MIN_LENGTH || action.n > MAX_LENGTH || action.n === state.n) return state;
      return { ...state, n: action.n, padding: resizeVector(state.padding, action.n, true), row: clampIndex(state.row, action.n), preset: null };
    }
    case "setCausal":
      return action.causal === state.causal ? state : { ...state, causal: action.causal, preset: null };
    case "togglePadding":
      if (!Number.isInteger(action.index) || action.index < 0 || action.index >= state.n) return state;
      return { ...state, padding: state.padding.map((real, i) => (i === action.index ? !real : real)), preset: null };
    case "selectRow":
      return Number.isInteger(action.row) && action.row >= 0 && action.row < state.n ? { ...state, row: action.row } : state;
    case "loadPreset":
      return fromPreset(action.id) ?? state;
    case "reset":
      return INITIAL_MASK_STATE;
  }
}

export interface MaskView {
  /** The four masks side by side: none, causal only, padding only, and what is actually applied. */
  unmasked: boolean[][];
  causalOnly: boolean[][];
  paddingOnly: boolean[][];
  applied: boolean[][];
  /** Attention with the applied mask, and without any mask, on the same inputs. */
  masked: SelfAttentionResult;
  unmaskedResult: SelfAttentionResult;
  /** Keys the selected query may attend to. */
  allowedKeys: number[];
  hasPadding: boolean;
}

export function maskView(state: MaskState): Computed<MaskView> {
  return compute(() => {
    const x = SEQUENCE_X.slice(0, state.n);
    const options = { causal: state.causal, ...(state.padding.includes(false) ? { keyPadding: state.padding } : {}) };
    const applied = resolveAttentionMask(options, state.n, state.n);
    return {
      unmasked: resolveAttentionMask({}, state.n, state.n),
      causalOnly: createCausalMask(state.n),
      paddingOnly: createPaddingMask(state.padding, state.n),
      applied,
      masked: selfAttention(x, SEQUENCE_WEIGHTS, options),
      unmaskedResult: selfAttention(x, SEQUENCE_WEIGHTS),
      allowedKeys: (applied[clampIndex(state.row, state.n)] ?? []).flatMap((ok, j) => (ok ? [j] : [])),
      hasPadding: state.padding.includes(false),
    };
  });
}
