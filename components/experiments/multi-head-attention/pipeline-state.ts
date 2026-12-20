/**
 * Explorer 6 (the complete layer): editable embeddings, head count, packed weights, a position
 * method, masks, W^O and an optional b_O. One call to multiHeadAttention in lib/attention computes
 * everything, and the inspector reads its intermediate results, so changing the inspected stage never
 * changes the configuration. Position is applied in exactly one place by the library: learned and
 * sinusoidal vectors are added to X once, before the projections; RoPE rotates each head's Q and K
 * after the split; V is never rotated.
 */
import {
  LEARNED_TABLE_8,
  MAX_TOKENS,
  MODEL_WIDTH,
  SEQUENCE_X,
  copyMatrix,
  outputWeights,
  packedWeights,
  syntheticMatrix,
  type OutputSource,
  type WeightSource,
} from "../../../content/experiments/multi-head-attention/presets";
import { multiHeadAttention, type MultiHeadResult } from "../../../lib/attention/multi-head";
import {
  multiHeadAttentionCost,
  multiHeadMemoryEstimate,
  multiHeadParameterCount,
  type MultiHeadAttentionCost,
  type MultiHeadMemoryEstimate,
  type MultiHeadParameterCount,
} from "../../../lib/attention/multi-head-cost";
import type { PositionOption } from "../../../lib/attention/types";
import { clampIndex, compute, editCell, resizeVector, type Computed } from "../self-attention/matrix-edit";
import { maskOptions, MASK_MODES, type MaskMode } from "./head-state";

export const PIPELINE_HEADS = [1, 2, 4, 8] as const;
export type PipelineHeads = (typeof PIPELINE_HEADS)[number];
export type PipelinePosition = PositionOption["method"];

export const PIPELINE_POSITIONS: readonly { value: PipelinePosition; label: string; where: string }[] = [
  { value: "none", label: "None", where: "No positional information: the layer cannot tell the tokens' order apart." },
  { value: "sinusoidal", label: "Sinusoidal", where: "A fixed sinusoidal vector per position is added to X once, before the projections, so every head's Q, K and V carry position." },
  { value: "learned", label: "Learned", where: "A learned vector per position (here a synthetic table, not trained) is added to X once, before the projections." },
  { value: "rope", label: "RoPE", where: "X is not changed. After the projections and the split, each head rotates its own Q_i and K_i by position; V_i is not rotated." },
];

/** A small synthetic output bias, used when b_O is switched on. */
export const PIPELINE_BIAS: readonly number[] = syntheticMatrix(1, MODEL_WIDTH, 53, 0.5)[0] ?? [];

/** The stages the inspector can show, in the order the layer computes them. */
export const PIPELINE_STAGES = [
  { id: "input", label: "1 · X", perHead: false },
  { id: "packed", label: "2 · Packed Q, K, V", perHead: false },
  { id: "split", label: "3 · Split into heads", perHead: true },
  { id: "rope", label: "4 · RoPE on Q_i, K_i", perHead: true },
  { id: "scores", label: "5 · Scores and mask", perHead: true },
  { id: "weights", label: "6 · Softmax weights", perHead: true },
  { id: "head-output", label: "7 · head_i = A_i·V_i", perHead: true },
  { id: "concat", label: "8 · Concat", perHead: false },
  { id: "output", label: "9 · Output", perHead: false },
] as const;
export type PipelineStage = (typeof PIPELINE_STAGES)[number]["id"];

export interface PipelineState {
  /** All eight embedding rows; the first n are used, so shortening and lengthening keeps edits. */
  x: number[][];
  n: number;
  heads: PipelineHeads;
  source: WeightSource;
  output: OutputSource;
  useBias: boolean;
  position: PipelinePosition;
  mask: MaskMode;
  padding: boolean[];
  stage: PipelineStage;
  inspectHead: number;
  preset: string | null;
}

export interface PipelinePreset {
  id: string;
  label: string;
  description: string;
  settings: Omit<PipelineState, "x" | "stage" | "inspectHead" | "preset">;
}

export const PIPELINE_PRESETS: readonly PipelinePreset[] = [
  {
    id: "lesson",
    label: "Lesson example",
    description: "Exactly the Learn lesson: three tokens, two heads, the hand-made weights and the sum-and-difference W^O. No positions, no mask.",
    settings: { n: 3, heads: 2, source: "lesson", output: "lesson", useBias: false, position: "none", mask: "none", padding: [true, true, true] },
  },
  {
    id: "decoder",
    label: "Decoder-style",
    description: "Six tokens, four heads, RoPE and a causal mask, with synthetic weights: the arrangement of a decoder-only language model's attention layer (illustrative values).",
    settings: { n: 6, heads: 4, source: "synthetic-a", output: "synthetic", useBias: false, position: "rope", mask: "causal", padding: [true, true, true, true, true, true] },
  },
  {
    id: "encoder",
    label: "Encoder with padding",
    description: "Five tokens of which the last is padding, sinusoidal positions added once to X, two heads, no causal mask: an encoder's attention on a padded batch row.",
    settings: { n: 5, heads: 2, source: "synthetic-b", output: "identity", useBias: true, position: "sinusoidal", mask: "padding", padding: [true, true, true, true, false] },
  },
  {
    id: "rope-odd",
    label: "RoPE needs even d_k",
    description: "Eight heads of d_k = 1 with RoPE: rotation needs pairs of coordinates, so the library refuses the configuration and says why.",
    settings: { n: 4, heads: 8, source: "synthetic-a", output: "identity", useBias: false, position: "rope", mask: "none", padding: [true, true, true, true] },
  },
];

const fromPreset = (id: string, x: number[][] = copyMatrix(SEQUENCE_X)): PipelineState | null => {
  const preset = PIPELINE_PRESETS.find((candidate) => candidate.id === id);
  return preset ? { ...preset.settings, padding: [...preset.settings.padding], x, stage: "input", inspectHead: 0, preset: id } : null;
};

export const INITIAL_PIPELINE_STATE: PipelineState = fromPreset("lesson") ?? {
  x: copyMatrix(SEQUENCE_X),
  n: 3,
  heads: 2,
  source: "lesson",
  output: "lesson",
  useBias: false,
  position: "none",
  mask: "none",
  padding: [true, true, true],
  stage: "input",
  inspectHead: 0,
  preset: null,
};

export type PipelineAction =
  | { type: "editX"; row: number; column: number; raw: string }
  | { type: "setLength"; n: number }
  | { type: "setHeads"; heads: PipelineHeads }
  | { type: "setSource"; source: WeightSource }
  | { type: "setOutput"; output: OutputSource }
  | { type: "setBias"; useBias: boolean }
  | { type: "setPosition"; position: PipelinePosition }
  | { type: "setMask"; mask: MaskMode }
  | { type: "togglePadding"; index: number }
  | { type: "inspect"; stage: PipelineStage }
  | { type: "inspectHead"; head: number }
  | { type: "loadPreset"; id: string }
  | { type: "resetEmbeddings" }
  | { type: "reset" };

/** A settings change: keeps the inspected stage and head (clamped), and marks the state as edited. */
const edited = (state: PipelineState, changes: Partial<PipelineState>): PipelineState => {
  const next = { ...state, ...changes, preset: null };
  return { ...next, inspectHead: clampIndex(next.inspectHead, next.heads) };
};

export function pipelineReducer(state: PipelineState, action: PipelineAction): PipelineState {
  switch (action.type) {
    case "editX": {
      const x = editCell(state.x, action.row, action.column, action.raw);
      return x ? edited(state, { x }) : state;
    }
    case "setLength":
      if (!Number.isInteger(action.n) || action.n < 1 || action.n > MAX_TOKENS || action.n === state.n) return state;
      return edited(state, { n: action.n, padding: resizeVector(state.padding, action.n, true) });
    case "setHeads":
      return (PIPELINE_HEADS as readonly number[]).includes(action.heads) && action.heads !== state.heads ? edited(state, { heads: action.heads }) : state;
    case "setSource":
      return action.source === state.source ? state : edited(state, { source: action.source });
    case "setOutput":
      return action.output === state.output ? state : edited(state, { output: action.output });
    case "setBias":
      return action.useBias === state.useBias ? state : edited(state, { useBias: action.useBias });
    case "setPosition":
      return PIPELINE_POSITIONS.some((p) => p.value === action.position) && action.position !== state.position ? edited(state, { position: action.position }) : state;
    case "setMask":
      return MASK_MODES.some((m) => m.value === action.mask) && action.mask !== state.mask ? edited(state, { mask: action.mask }) : state;
    case "togglePadding":
      if (!Number.isInteger(action.index) || action.index < 0 || action.index >= state.n) return state;
      return edited(state, { padding: state.padding.map((real, i) => (i === action.index ? !real : real)) });
    case "inspect":
      return PIPELINE_STAGES.some((s) => s.id === action.stage) ? { ...state, stage: action.stage } : state;
    case "inspectHead":
      return Number.isInteger(action.head) && action.head >= 0 && action.head < state.heads ? { ...state, inspectHead: action.head } : state;
    case "loadPreset": {
      const next = fromPreset(action.id, state.x);
      return next ? { ...next, stage: state.stage } : state;
    }
    case "resetEmbeddings":
      return edited(state, { x: copyMatrix(SEQUENCE_X) });
    case "reset":
      return INITIAL_PIPELINE_STATE;
  }
}

export function positionOption(method: PipelinePosition): PositionOption {
  switch (method) {
    case "none":
      return { method: "none" };
    case "sinusoidal":
      return { method: "sinusoidal" };
    case "learned":
      return { method: "learned", table: LEARNED_TABLE_8 };
    case "rope":
      return { method: "rope" };
  }
}

export interface PipelineView {
  result: MultiHeadResult;
  parameters: MultiHeadParameterCount;
  cost: MultiHeadAttentionCost;
  memory: MultiHeadMemoryEstimate;
  /** This layer has no b_q, b_k, b_v; b_O adds d_model numbers when switched on. */
  biasValues: number;
  wo: readonly (readonly number[])[];
}

export function pipelineView(state: PipelineState): Computed<PipelineView> {
  return compute(() => {
    const config = { dModel: MODEL_WIDTH, heads: state.heads };
    const wo = outputWeights(state.output);
    const result = multiHeadAttention(
      state.x.slice(0, state.n),
      { ...packedWeights(state.source), wo, ...(state.useBias ? { bo: PIPELINE_BIAS } : {}) },
      config,
      { ...maskOptions(state.mask, state.padding), position: positionOption(state.position) },
    );
    return {
      result,
      parameters: multiHeadParameterCount(config, { bias: false }),
      cost: multiHeadAttentionCost(state.n, config),
      memory: multiHeadMemoryEstimate(state.n, config, { bias: false }),
      biasValues: state.useBias ? MODEL_WIDTH : 0,
      wo,
    };
  });
}
