/**
 * State and views of the Transformer Blocks Lab's six explorers. Reducers are pure; every number in
 * a view comes from lib/transformer (and lib/attention for the attention sub-layer). Components only render.
 */
import {
  ACTIVATION_PRESETS,
  LAB_D_MODEL,
  LAB_HEADS,
  LAB_X,
  MAX_LAB_TOKENS,
  NORM_PRESETS,
  attentionWeights,
  copyRows,
  ffnWeights,
  swiGluWeights,
  type WeightSet,
} from "../../../content/experiments/transformer-blocks/presets";
import { gelu, geluTanh, relu, silu, type ActivationName } from "../../../lib/transformer/activations";
import { transformerBlock, transformerStack, MAX_BLOCKS, type Arrangement, type NormKind, type TransformerBlockParams, type TransformerBlockResult, type TransformerStackResult } from "../../../lib/transformer/block";
import { blockParameterCount, blockCost } from "../../../lib/transformer/cost";
import { addResidual, feedForward, layerNorm, rmsNorm, swiGlu, type FeedForwardResult, type NormResult } from "../../../lib/transformer/layers";
import { clampIndex, compute, editCell, editEntry, resizeVector, type Computed } from "../self-attention/matrix-edit";

const LIMIT = 9.99;

// ── 1. Activations ──────────────────────────────────────────────────────────────

export interface ActivationState {
  values: number[];
  selected: number;
  preset: string | null;
}
const activationPreset = (id: string): ActivationState | null => {
  const p = ACTIVATION_PRESETS.find((c) => c.id === id);
  return p ? { values: [...p.values], selected: 2, preset: id } : null;
};
export const INITIAL_ACTIVATION: ActivationState = activationPreset("spread") ?? { values: [0], selected: 0, preset: null };
export type ActivationAction = { type: "edit"; index: number; raw: string } | { type: "select"; index: number } | { type: "preset"; id: string } | { type: "reset" };

export function activationReducer(state: ActivationState, action: ActivationAction): ActivationState {
  switch (action.type) {
    case "edit": {
      const values = editEntry(state.values, action.index, action.raw, LIMIT);
      return values ? { ...state, values, selected: action.index, preset: null } : state;
    }
    case "select":
      return { ...state, selected: clampIndex(action.index, state.values.length) };
    case "preset":
      return activationPreset(action.id) ?? state;
    case "reset":
      return INITIAL_ACTIVATION;
  }
}

export interface ActivationRow {
  x: number;
  relu: number;
  gelu: number;
  geluTanh: number;
  silu: number;
}
export const activationView = (state: ActivationState): ActivationRow[] => state.values.map((x) => ({ x, relu: relu(x), gelu: gelu(x), geluTanh: geluTanh(x), silu: silu(x) }));

/** Curve samples for the chart, from the library functions. */
export const ACTIVATION_CURVES = (() => {
  const xs = Array.from({ length: 161 }, (_, i) => -10 + i * 0.125);
  return { xs, relu: xs.map(relu), gelu: xs.map(gelu), silu: xs.map(silu) };
})();

// ── 2. FFN and SwiGLU ───────────────────────────────────────────────────────────

export type FfnKind = "standard" | "swiglu";
export interface FfnState {
  x: number[][];
  kind: FfnKind;
  activation: ActivationName;
  weights: WeightSet;
  token: number;
}
export const INITIAL_FFN: FfnState = { x: copyRows(LAB_X.slice(0, 2)), kind: "standard", activation: "relu", weights: "lesson", token: 1 };
export type FfnAction =
  | { type: "edit"; row: number; column: number; raw: string }
  | { type: "kind"; kind: FfnKind }
  | { type: "activation"; activation: ActivationName }
  | { type: "weights"; weights: WeightSet }
  | { type: "token"; token: number }
  | { type: "reset" };

export function ffnReducer(state: FfnState, action: FfnAction): FfnState {
  switch (action.type) {
    case "edit": {
      const x = editCell(state.x, action.row, action.column, action.raw, LIMIT);
      return x ? { ...state, x } : state;
    }
    case "kind":
      return { ...state, kind: action.kind };
    case "activation":
      return { ...state, activation: action.activation };
    case "weights":
      return { ...state, weights: action.weights };
    case "token":
      return { ...state, token: clampIndex(action.token, state.x.length) };
    case "reset":
      return INITIAL_FFN;
  }
}

export const ffnView = (state: FfnState): Computed<FeedForwardResult> =>
  compute(() => (state.kind === "swiglu" ? swiGlu(state.x, swiGluWeights(state.weights)) : feedForward(state.x, ffnWeights(state.weights), state.activation)));

// ── 3. Residual connections ─────────────────────────────────────────────────────

export interface ResidualState {
  x: number[];
  /** The sub-layer output f(x): typed, or the FFN's output for x. */
  update: number[];
  source: "typed" | "ffn";
  /** Multiplies the update before it is added: 0 = skip the sub-layer, 1 = the real residual. */
  scale: number;
}
export const INITIAL_RESIDUAL: ResidualState = { x: [1, 2, 3, 4], update: [0.5, -2, 1, 0], source: "typed", scale: 1 };
export type ResidualAction = { type: "editX"; index: number; raw: string } | { type: "editUpdate"; index: number; raw: string } | { type: "source"; source: "typed" | "ffn" } | { type: "scale"; scale: number } | { type: "reset" };

export function residualReducer(state: ResidualState, action: ResidualAction): ResidualState {
  switch (action.type) {
    case "editX": {
      const x = editEntry(state.x, action.index, action.raw, LIMIT);
      return x ? { ...state, x } : state;
    }
    case "editUpdate": {
      const update = editEntry(state.update, action.index, action.raw, LIMIT);
      return update ? { ...state, update, source: "typed" } : state;
    }
    case "source":
      return { ...state, source: action.source };
    case "scale":
      return Number.isFinite(action.scale) ? { ...state, scale: Math.min(2, Math.max(0, action.scale)) } : state;
    case "reset":
      return INITIAL_RESIDUAL;
  }
}

export interface ResidualView {
  x: number[];
  update: number[];
  scaled: number[];
  output: number[];
  /** ‖output − x‖ / ‖x‖: how much the sub-layer changed the stream. */
  relativeChange: number;
}
export const residualView = (state: ResidualState): Computed<ResidualView> =>
  compute(() => {
    const update = state.source === "ffn" ? (feedForward([state.x], ffnWeights("lesson"), "relu").output[0] ?? []) : state.update;
    const scaled = update.map((v) => v * state.scale);
    const output = addResidual([state.x], [scaled])[0] ?? [];
    const norm = (v: readonly number[]) => Math.sqrt(v.reduce((s, a) => s + a * a, 0));
    return { x: state.x, update, scaled, output, relativeChange: norm(scaled) / Math.max(norm(state.x), 1e-12) };
  });

// ── 4. LayerNorm and RMSNorm ────────────────────────────────────────────────────

export const EPSILONS = [1e-6, 1e-5, 1e-3, 0.1, 1] as const;
export interface NormState {
  x: number[];
  gamma: number[];
  beta: number[];
  epsilon: number;
  preset: string | null;
}
const normPreset = (id: string): NormState | null => {
  const p = NORM_PRESETS.find((c) => c.id === id);
  return p ? { x: [...p.x], gamma: [...p.gamma], beta: [...p.beta], epsilon: 1e-5, preset: id } : null;
};
export const INITIAL_NORM: NormState = normPreset("lesson") ?? { x: [1, 2, 3, 4], gamma: [1, 1, 1, 1], beta: [0, 0, 0, 0], epsilon: 1e-5, preset: null };
export type NormAction =
  | { type: "edit"; field: "x" | "gamma" | "beta"; index: number; raw: string }
  | { type: "epsilon"; epsilon: number }
  | { type: "width"; width: number }
  | { type: "preset"; id: string }
  | { type: "reset" };

export function normReducer(state: NormState, action: NormAction): NormState {
  switch (action.type) {
    case "edit": {
      const next = editEntry(state[action.field], action.index, action.raw, action.field === "x" ? 999 : LIMIT);
      return next ? { ...state, [action.field]: next, preset: null } : state;
    }
    case "epsilon":
      return (EPSILONS as readonly number[]).includes(action.epsilon) ? { ...state, epsilon: action.epsilon, preset: null } : state;
    case "width": {
      if (!Number.isInteger(action.width) || action.width < 2 || action.width > 8) return state;
      return { ...state, x: resizeVector(state.x, action.width, 0), gamma: resizeVector(state.gamma, action.width, 1), beta: resizeVector(state.beta, action.width, 0), preset: null };
    }
    case "preset":
      return normPreset(action.id) ?? state;
    case "reset":
      return INITIAL_NORM;
  }
}

export const normView = (state: NormState): Computed<{ layer: NormResult; rms: NormResult; centred: number[]; standardised: number[] }> =>
  compute(() => {
    const layer = layerNorm([state.x], { gamma: state.gamma, beta: state.beta, epsilon: state.epsilon });
    const rms = rmsNorm([state.x], { gamma: state.gamma, epsilon: state.epsilon });
    const mean = layer.means[0] ?? 0;
    const centred = state.x.map((v) => v - mean);
    return { layer, rms, centred, standardised: layerNorm([state.x], { epsilon: state.epsilon }).output[0] ?? [] };
  });

// ── 5. Pre-LN versus Post-LN, and 6. the complete block ─────────────────────────

export interface BlockSettings {
  n: number;
  x: number[][];
  weights: WeightSet;
  norm: NormKind;
  ffn: FfnKind;
  activation: ActivationName;
  causal: boolean;
}

export function blockParams(settings: Pick<BlockSettings, "weights" | "norm" | "ffn" | "activation">): TransformerBlockParams {
  return {
    attention: { weights: attentionWeights(settings.weights), config: { dModel: LAB_D_MODEL, heads: LAB_HEADS } },
    norm1: { kind: settings.norm },
    ffn: settings.ffn === "swiglu" ? { kind: "swiglu", weights: swiGluWeights(settings.weights) } : { kind: "standard", activation: settings.activation, weights: ffnWeights(settings.weights) },
    norm2: { kind: settings.norm },
  };
}

export interface CompareState extends BlockSettings {
  token: number;
}
export const INITIAL_COMPARE: CompareState = { n: 2, x: copyRows(LAB_X), weights: "lesson", norm: "layer", ffn: "standard", activation: "relu", causal: false, token: 0 };

export type BlockSettingsAction =
  | { type: "edit"; row: number; column: number; raw: string }
  | { type: "length"; n: number }
  | { type: "weights"; weights: WeightSet }
  | { type: "norm"; norm: NormKind }
  | { type: "ffn"; ffn: FfnKind }
  | { type: "activation"; activation: ActivationName }
  | { type: "causal"; causal: boolean };

function settingsReducer<S extends BlockSettings>(state: S, action: BlockSettingsAction): S {
  switch (action.type) {
    case "edit": {
      const x = editCell(state.x, action.row, action.column, action.raw, LIMIT);
      return x ? { ...state, x } : state;
    }
    case "length":
      return Number.isInteger(action.n) && action.n >= 1 && action.n <= MAX_LAB_TOKENS ? { ...state, n: action.n } : state;
    case "weights":
      return { ...state, weights: action.weights };
    case "norm":
      return { ...state, norm: action.norm };
    case "ffn":
      return { ...state, ffn: action.ffn };
    case "activation":
      return { ...state, activation: action.activation };
    case "causal":
      return { ...state, causal: action.causal };
  }
}

export type CompareAction = BlockSettingsAction | { type: "token"; token: number } | { type: "reset" };
export function compareReducer(state: CompareState, action: CompareAction): CompareState {
  if (action.type === "reset") return INITIAL_COMPARE;
  if (action.type === "token") return { ...state, token: clampIndex(action.token, state.n) };
  const next = settingsReducer(state, action);
  return { ...next, token: clampIndex(next.token, next.n) };
}

export interface CompareView {
  pre: TransformerBlockResult;
  post: TransformerBlockResult;
  /** |pre − post| for every output value. */
  difference: number[][];
}
export const compareView = (state: CompareState): Computed<CompareView> =>
  compute(() => {
    const params = blockParams(state);
    const x = state.x.slice(0, state.n);
    const options = state.causal ? { causal: true } : {};
    const pre = transformerBlock(x, params, "pre", options);
    const post = transformerBlock(x, params, "post", options);
    return { pre, post, difference: pre.output.map((row, i) => row.map((v, j) => Math.abs(v - (post.output[i]?.[j] ?? 0)))) };
  });

export const BLOCK_STAGES = ["input", "norm1", "attention", "residual1", "norm2", "ffn", "residual2", "output"] as const;
export type BlockStage = (typeof BLOCK_STAGES)[number];

export interface StackState extends BlockSettings {
  blocks: number;
  arrangement: Arrangement;
  finalNorm: boolean;
  inspectBlock: number;
  stage: BlockStage;
}
export const INITIAL_STACK: StackState = { n: 3, x: copyRows(LAB_X), weights: "lesson", norm: "layer", ffn: "standard", activation: "gelu", causal: true, blocks: 2, arrangement: "pre", finalNorm: true, inspectBlock: 0, stage: "attention" };
export const MAX_LAB_BLOCKS = 6;

export type StackAction =
  | BlockSettingsAction
  | { type: "blocks"; blocks: number }
  | { type: "arrangement"; arrangement: Arrangement }
  | { type: "finalNorm"; finalNorm: boolean }
  | { type: "inspect"; block: number }
  | { type: "stage"; stage: BlockStage }
  | { type: "reset" };

export function stackReducer(state: StackState, action: StackAction): StackState {
  switch (action.type) {
    case "reset":
      return INITIAL_STACK;
    case "blocks":
      if (!Number.isInteger(action.blocks) || action.blocks < 1 || action.blocks > Math.min(MAX_LAB_BLOCKS, MAX_BLOCKS)) return state;
      return { ...state, blocks: action.blocks, inspectBlock: clampIndex(state.inspectBlock, action.blocks) };
    case "arrangement":
      return { ...state, arrangement: action.arrangement };
    case "finalNorm":
      return { ...state, finalNorm: action.finalNorm };
    case "inspect":
      return { ...state, inspectBlock: clampIndex(action.block, state.blocks) };
    case "stage":
      return (BLOCK_STAGES as readonly string[]).includes(action.stage) ? { ...state, stage: action.stage } : state;
    default:
      return settingsReducer(state, action);
  }
}

export interface StackView {
  stack: TransformerStackResult;
  parameters: number;
  multiplications: number;
  ffnShare: number;
}
export const stackView = (state: StackState): Computed<StackView> =>
  compute(() => {
    const params = blockParams(state);
    const stack = transformerStack(state.x.slice(0, state.n), Array.from({ length: state.blocks }, () => params), state.arrangement, state.causal ? { causal: true } : {}, state.finalNorm ? { kind: state.norm } : undefined);
    const config = { dModel: LAB_D_MODEL, heads: LAB_HEADS, dFf: 8, ffn: state.ffn, norm: state.norm, bias: false } as const;
    const cost = blockCost(state.n, config);
    return { stack, parameters: state.blocks * blockParameterCount(config).total + (state.finalNorm ? (state.norm === "layer" ? 8 : 4) : 0), multiplications: state.blocks * cost.totalMultiplications, ffnShare: cost.ffnShare };
  });

/** The matrices of one stage of one block, for the inspector. Pre-LN and Post-LN differ in where the norms sit. */
export function stageTensors(block: TransformerBlockResult, stage: BlockStage): { name: string; values: number[][] }[] {
  switch (stage) {
    case "input":
      return [{ name: "x", values: block.input }];
    case "norm1":
      return block.norm1 ? [{ name: "Norm₁(x)", values: block.norm1.output }] : [{ name: "(Post-LN: attention reads x directly)", values: block.input }];
    case "attention":
      return [{ name: "MHA output", values: block.attention.output }, ...block.attention.heads.map((h) => ({ name: `A_${h.head + 1}`, values: h.weights }))];
    case "residual1":
      return block.postNorm1 ? [{ name: "x + MHA", values: block.residual1 }, { name: "h = Norm₁(x + MHA)", values: block.hidden }] : [{ name: "h = x + MHA", values: block.hidden }];
    case "norm2":
      return block.norm2 ? [{ name: "Norm₂(h)", values: block.norm2.output }] : [{ name: "(Post-LN: the FFN reads h directly)", values: block.hidden }];
    case "ffn":
      return [{ name: "hidden", values: block.ffn.hidden }, { name: "activated", values: block.ffn.activated }, ...(block.ffn.gated ? [{ name: "gated", values: block.ffn.gated }] : []), { name: "FFN output", values: block.ffn.output }];
    case "residual2":
      return block.postNorm2 ? [{ name: "h + FFN", values: block.residual2 }] : [{ name: "y = h + FFN", values: block.residual2 }];
    case "output":
      return [{ name: "y", values: block.output }];
  }
}
