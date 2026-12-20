/**
 * Explorer 5 (concatenation and W^O): fixed X and projections (d_model = 4, two heads of d_v = 2),
 * an editable W^O [4 × 4] and optional bias b_O [4]. multiHeadAttention in lib/attention computes the
 * head outputs, the concatenation and the output; this module adds the per-feature breakdown
 * (productTerms, headContributions) and, for contrast only, the heads' average, which is NOT what
 * multi-head attention computes.
 */
import { OUTPUT_LAB_WEIGHTS, OUTPUT_LAB_X, OUTPUT_PRESETS, copyMatrix, identity } from "../../../content/experiments/multi-head-attention/presets";
import { headContributions, productTerms } from "../../../content/multi-head-attention/derived";
import { multiHeadAttention, type MultiHeadResult } from "../../../lib/attention/multi-head";
import { clampIndex, compute, editCell, editEntry, type Computed } from "../self-attention/matrix-edit";

export const OUTPUT_HEADS = 2;
export const OUTPUT_D_MODEL = 4;
export const OUTPUT_D_V = 2;

export type OutputMask = "none" | "causal" | "first-masked";
export const OUTPUT_MASKS: readonly { value: OutputMask; label: string; description: string }[] = [
  { value: "none", label: "No mask", description: "Every query may attend to every key." },
  { value: "causal", label: "Causal", description: "Query i attends only to keys j ≤ i." },
  { value: "first-masked", label: "t₀ fully masked", description: "Causal plus t₀ as padding: query t₀ has no valid key, so every head outputs 0 for it and its final output is b_O." },
];

export interface OutputState {
  wo: number[][];
  bo: number[];
  useBias: boolean;
  mask: OutputMask;
  token: number;
  feature: number;
  preset: string | null;
}

const fromPreset = (id: string): OutputState | null => {
  const preset = OUTPUT_PRESETS.find((candidate) => candidate.id === id);
  return preset ? { wo: copyMatrix(preset.wo), bo: [...preset.bo], useBias: preset.bo.some((v) => v !== 0), mask: "none", token: 1, feature: 0, preset: id } : null;
};

export const INITIAL_OUTPUT_STATE: OutputState = fromPreset("mix") ?? { wo: identity(4), bo: [0, 0, 0, 0], useBias: false, mask: "none", token: 1, feature: 0, preset: null };

export type OutputAction =
  | { type: "editWo"; row: number; column: number; raw: string }
  | { type: "editBias"; index: number; raw: string }
  | { type: "setBias"; useBias: boolean }
  | { type: "setMask"; mask: OutputMask }
  | { type: "selectCell"; token: number; feature: number }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

export function outputReducer(state: OutputState, action: OutputAction): OutputState {
  switch (action.type) {
    case "editWo": {
      const wo = editCell(state.wo, action.row, action.column, action.raw);
      return wo ? { ...state, wo, preset: null } : state;
    }
    case "editBias": {
      const bo = editEntry(state.bo, action.index, action.raw);
      return bo ? { ...state, bo, preset: null } : state;
    }
    case "setBias":
      return action.useBias === state.useBias ? state : { ...state, useBias: action.useBias, preset: null };
    case "setMask":
      return OUTPUT_MASKS.some((m) => m.value === action.mask) && action.mask !== state.mask ? { ...state, mask: action.mask } : state;
    case "selectCell":
      return { ...state, token: clampIndex(action.token, OUTPUT_LAB_X.length), feature: clampIndex(action.feature, OUTPUT_D_MODEL) };
    case "loadPreset":
      return fromPreset(action.id) ?? state;
    case "reset":
      return INITIAL_OUTPUT_STATE;
  }
}

const MASK_OPTIONS: Record<OutputMask, { causal?: boolean; keyPadding?: boolean[] }> = {
  none: {},
  causal: { causal: true },
  "first-masked": { causal: true, keyPadding: [false, true, true] },
};

export interface OutputView {
  result: MultiHeadResult;
  /** concat[token][r] · W^O[r][feature] for r = 0 … h·d_v − 1. */
  terms: number[];
  /** The terms summed per head: how much each head adds to the selected output feature. */
  perHead: number[];
  bias: number;
  /** For the selected token: byFeature[f][h] = head h's share of output feature f (bias not included). */
  byFeature: number[][];
  /** (head_1 + head_2) / 2, [n × d_v]: what averaging would give. Shown only as a contrast. */
  average: number[][];
}

export function outputView(state: OutputState): Computed<OutputView> {
  return compute(() => {
    const result = multiHeadAttention(
      OUTPUT_LAB_X,
      { ...OUTPUT_LAB_WEIGHTS, wo: state.wo, ...(state.useBias ? { bo: state.bo } : {}) },
      { dModel: OUTPUT_D_MODEL, heads: OUTPUT_HEADS },
      MASK_OPTIONS[state.mask],
    );
    const token = clampIndex(state.token, OUTPUT_LAB_X.length);
    const feature = clampIndex(state.feature, OUTPUT_D_MODEL);
    const tokenTerms = productTerms(result.concatenated, state.wo)[token] ?? [];
    const terms = tokenTerms[feature] ?? [];
    const outputs = result.heads.map((head) => head.output);
    return {
      result,
      terms,
      perHead: headContributions(terms, OUTPUT_D_V),
      bias: state.useBias ? (state.bo[feature] ?? 0) : 0,
      byFeature: tokenTerms.map((featureTerms) => headContributions(featureTerms, OUTPUT_D_V)),
      average: (outputs[0] ?? []).map((row, i) => row.map((_, c) => outputs.reduce((sum, out) => sum + (out[i]?.[c] ?? 0), 0) / outputs.length)),
    };
  });
}
