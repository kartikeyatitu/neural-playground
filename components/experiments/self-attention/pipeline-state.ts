/**
 * Explorer 6 (complete pipeline): X → position → Q/K/V → QKᵀ → scale → mask → softmax → A·V.
 * One positional method at a time, applied by selfAttentionWithPositions in lib/attention, so a
 * position can never be added and rotated at once.
 */
import { LEARNED_TABLE, PIPELINE_PRESETS, SEQUENCE_WEIGHTS, SEQUENCE_X, type PipelinePosition } from "../../../content/experiments/self-attention/presets";
import { selfAttentionWithPositions } from "../../../lib/attention/self-attention";
import type { PositionOption, PositionedSelfAttentionResult } from "../../../lib/attention/types";
import { compute, resizeVector, type Computed } from "./matrix-edit";

export const DEFAULT_PIPELINE_PRESET = "lesson";
export const PIPELINE_LENGTHS = [1, 2, 3, 4, 5, 6] as const;
export const POSITION_METHODS: readonly { value: PipelinePosition; label: string; where: string }[] = [
  { value: "none", label: "None", where: "No positional information: attention treats the tokens as an unordered set." },
  { value: "learned", label: "Learned", where: "A learned vector per position is added to X before the projections, so Q, K and V all carry position." },
  { value: "sinusoidal", label: "Sinusoidal", where: "A fixed sinusoidal vector per position is added to X before the projections, so Q, K and V all carry position." },
  { value: "rope", label: "RoPE", where: "X is not changed. After the projections, query i and key j are rotated by their positions; V is not rotated." },
];

export interface PipelineState {
  n: number;
  position: PipelinePosition;
  causal: boolean;
  /** true = real token, false = padding. */
  padding: boolean[];
  preset: string | null;
}

export type PipelineAction =
  | { type: "setLength"; n: number }
  | { type: "setPosition"; position: PipelinePosition }
  | { type: "setCausal"; causal: boolean }
  | { type: "togglePadding"; index: number }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

function fromPreset(id: string): PipelineState | null {
  const preset = PIPELINE_PRESETS.find((candidate) => candidate.id === id);
  return preset ? { n: preset.n, position: preset.position, causal: preset.causal, padding: [...preset.padding], preset: id } : null;
}

export const INITIAL_PIPELINE_STATE: PipelineState = fromPreset(DEFAULT_PIPELINE_PRESET) ?? { n: 3, position: "none", causal: false, padding: [true, true, true], preset: null };

export function pipelineReducer(state: PipelineState, action: PipelineAction): PipelineState {
  switch (action.type) {
    case "setLength":
      if (!(PIPELINE_LENGTHS as readonly number[]).includes(action.n) || action.n === state.n) return state;
      return { ...state, n: action.n, padding: resizeVector(state.padding, action.n, true), preset: null };
    case "setPosition":
      if (!POSITION_METHODS.some((method) => method.value === action.position) || action.position === state.position) return state;
      return { ...state, position: action.position, preset: null };
    case "setCausal":
      return action.causal === state.causal ? state : { ...state, causal: action.causal, preset: null };
    case "togglePadding":
      if (!Number.isInteger(action.index) || action.index < 0 || action.index >= state.n) return state;
      return { ...state, padding: state.padding.map((real, i) => (i === action.index ? !real : real)), preset: null };
    case "loadPreset":
      return fromPreset(action.id) ?? state;
    case "reset":
      return INITIAL_PIPELINE_STATE;
  }
}

/** The single PositionOption for the chosen method. */
export function positionOption(method: PipelinePosition): PositionOption {
  switch (method) {
    case "none":
      return { method: "none" };
    case "learned":
      return { method: "learned", table: LEARNED_TABLE };
    case "sinusoidal":
      return { method: "sinusoidal" };
    case "rope":
      return { method: "rope" };
  }
}

export function pipelineView(state: PipelineState): Computed<PositionedSelfAttentionResult> {
  return compute(() =>
    selfAttentionWithPositions(SEQUENCE_X.slice(0, state.n), SEQUENCE_WEIGHTS, positionOption(state.position), {
      causal: state.causal,
      ...(state.padding.includes(false) ? { keyPadding: state.padding } : {}),
    }),
  );
}
