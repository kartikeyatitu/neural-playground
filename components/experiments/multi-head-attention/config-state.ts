/**
 * Explorer 1 (head configuration and tensor shapes). Nothing is built here: the configuration is
 * resolved and counted by lib/attention (resolveMultiHeadConfig, multiHeadAttentionCost,
 * multiHeadParameterCount, multiHeadMemoryEstimate), which describe full-size models without
 * allocating any matrix. Whether the browser library could actually BUILD the matrices is checked
 * separately with validateMultiHeadConfig and the sequence limits.
 */
import { AttentionError } from "../../../lib/attention/errors";
import { MAX_ATTENTION_HEADS } from "../../../lib/attention/limits";
import { resolveMultiHeadConfig, validateMultiHeadConfig, type MultiHeadConfig, type ResolvedMultiHeadConfig } from "../../../lib/attention/multi-head";
import {
  multiHeadAttentionCost,
  multiHeadMemoryEstimate,
  multiHeadParameterCount,
  type MultiHeadAttentionCost,
  type MultiHeadMemoryEstimate,
  type MultiHeadParameterCount,
} from "../../../lib/attention/multi-head-cost";
import { assertEntries, assertSequenceLength } from "../../../lib/attention/validate";
import { compute, type Computed } from "../self-attention/matrix-edit";

export type HeadDimensionMode = "standard" | "explicit";
export type ConfigField = "n" | "batch" | "dModel" | "heads" | "dK" | "dV";

/** Input ranges. Wide enough for real models; the library's resolve step decides validity. */
export const CONFIG_LIMITS: Readonly<Record<ConfigField, { min: number; max: number; label: string }>> = {
  n: { min: 1, max: 131_072, label: "Sequence length n" },
  batch: { min: 1, max: 1024, label: "Batch size B" },
  dModel: { min: 1, max: 16_384, label: "Model width d_model" },
  heads: { min: 1, max: 256, label: "Heads h" },
  dK: { min: 1, max: 4096, label: "d_k per head" },
  dV: { min: 1, max: 4096, label: "d_v per head" },
};

export interface ConfigState {
  n: number;
  batch: number;
  dModel: number;
  heads: number;
  mode: HeadDimensionMode;
  /** Used only in explicit mode. */
  dK: number;
  dV: number;
  bytesPerValue: 2 | 4;
  preset: string | null;
}

export interface ConfigPreset {
  id: string;
  label: string;
  description: string;
  state: Omit<ConfigState, "preset">;
}

export const CONFIG_PRESETS: readonly ConfigPreset[] = [
  {
    id: "lesson",
    label: "Lesson example",
    description: "The Learn lesson's worked example: 3 tokens, d_model = 8, two heads of width 4.",
    state: { n: 3, batch: 1, dModel: 8, heads: 2, mode: "standard", dK: 4, dV: 4, bytesPerValue: 4 },
  },
  {
    id: "base",
    label: "Transformer base",
    description: "The original Transformer's base model (Vaswani et al., 2017): d_model = 512 and 8 heads, so d_k = d_v = 64. Sequence length and batch are chosen for illustration.",
    state: { n: 512, batch: 8, dModel: 512, heads: 8, mode: "standard", dK: 64, dV: 64, bytesPerValue: 4 },
  },
  {
    id: "gpt2",
    label: "GPT-2 small",
    description: "GPT-2 small's attention layer: d_model = 768 and 12 heads of 64, context 1,024 tokens; 16-bit values.",
    state: { n: 1024, batch: 1, dModel: 768, heads: 12, mode: "standard", dK: 64, dV: 64, bytesPerValue: 2 },
  },
  {
    id: "explicit",
    label: "Explicit d_k ≠ d_v",
    description: "d_k and d_v chosen explicitly: 6 heads of d_k = 16 and d_v = 24 on d_model = 96. The packed widths h·d_k = 96 and h·d_v = 144 differ from d_model, which is allowed.",
    state: { n: 16, batch: 2, dModel: 96, heads: 6, mode: "explicit", dK: 16, dV: 24, bytesPerValue: 4 },
  },
  {
    id: "invalid",
    label: "Does not divide",
    description: "d_model = 10 with 3 heads: 10 / 3 is not a whole number, so the default d_k = d_model / h does not exist. The error explains the two ways out.",
    state: { n: 4, batch: 1, dModel: 10, heads: 3, mode: "standard", dK: 4, dV: 4, bytesPerValue: 4 },
  },
];

const fromPreset = (id: string): ConfigState | null => {
  const preset = CONFIG_PRESETS.find((candidate) => candidate.id === id);
  return preset ? { ...preset.state, preset: id } : null;
};

export const INITIAL_CONFIG_STATE: ConfigState = fromPreset("lesson") ?? {
  n: 3,
  batch: 1,
  dModel: 8,
  heads: 2,
  mode: "standard",
  dK: 4,
  dV: 4,
  bytesPerValue: 4,
  preset: null,
};

export type ConfigAction =
  | { type: "setField"; field: ConfigField; value: number }
  | { type: "setMode"; mode: HeadDimensionMode }
  | { type: "setBytes"; bytes: 2 | 4 }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

export function configReducer(state: ConfigState, action: ConfigAction): ConfigState {
  switch (action.type) {
    case "setField": {
      const limits = CONFIG_LIMITS[action.field];
      // Half-typed or non-numeric input is ignored; whole numbers are clamped into the field's range.
      if (!Number.isFinite(action.value)) return state;
      const value = Math.min(limits.max, Math.max(limits.min, Math.round(action.value)));
      return value === state[action.field] ? state : { ...state, [action.field]: value, preset: null };
    }
    case "setMode":
      return action.mode === state.mode ? state : { ...state, mode: action.mode, preset: null };
    case "setBytes":
      return action.bytes === state.bytesPerValue ? state : { ...state, bytesPerValue: action.bytes, preset: null };
    case "loadPreset":
      return fromPreset(action.id) ?? state;
    case "reset":
      return INITIAL_CONFIG_STATE;
  }
}

/** The configuration passed to the library: d_k and d_v only in explicit mode. */
export function configOf(state: ConfigState): MultiHeadConfig {
  return state.mode === "explicit" ? { dModel: state.dModel, heads: state.heads, dK: state.dK, dV: state.dV } : { dModel: state.dModel, heads: state.heads };
}

/** One tensor of the layer: its name, its axes and their sizes. */
export interface ShapeRow {
  id: string;
  name: string;
  /** Axis names, e.g. ["B", "n", "h·d_k"]. */
  axes: readonly string[];
  sizes: readonly number[];
  /** What the step does. */
  note: string;
  /** Which dimension colours its last axis (for the drawing). */
  tone: "dModel" | "dK" | "dV" | "n" | "heads";
}

const product = (sizes: readonly number[]) => sizes.reduce((total, size) => total * size, 1);
export const elementCount = (row: ShapeRow): number => product(row.sizes);

/** Every tensor of one multi-head attention layer, in order, for a batch of B sequences (the batched layout PyTorch uses). */
export function shapeRows(config: ResolvedMultiHeadConfig, n: number, batch: number): ShapeRow[] {
  const { dModel, heads: h, dK, dV } = config;
  return [
    { id: "x", name: "X (embeddings + positions)", axes: ["B", "n", "d_model"], sizes: [batch, n, dModel], note: "One row of d_model numbers per token.", tone: "dModel" },
    { id: "wqk", name: "Wq, Wk (packed)", axes: ["d_model", "h·d_k"], sizes: [dModel, h * dK], note: "Every head's query (and key) columns side by side.", tone: "dK" },
    { id: "wv", name: "Wv (packed)", axes: ["d_model", "h·d_v"], sizes: [dModel, h * dV], note: "Every head's value columns side by side.", tone: "dV" },
    { id: "qk", name: "Q, K = X·Wq, X·Wk", axes: ["B", "n", "h·d_k"], sizes: [batch, n, h * dK], note: "One packed product computes every head's queries.", tone: "dK" },
    { id: "v", name: "V = X·Wv", axes: ["B", "n", "h·d_v"], sizes: [batch, n, h * dV], note: "Every head's values.", tone: "dV" },
    { id: "heads", name: "Q_i, K_i per head", axes: ["B", "h", "n", "d_k"], sizes: [batch, h, n, dK], note: "Split the last axis into h blocks of d_k and move h forward: no numbers change.", tone: "dK" },
    { id: "scores", name: "S_i = Q_i·K_i^T", axes: ["B", "h", "n", "n"], sizes: [batch, h, n, n], note: "One n × n score matrix per head: the part that grows with n².", tone: "n" },
    { id: "weights", name: "A_i = softmax(S_i × scale + M)", axes: ["B", "h", "n", "n"], sizes: [batch, h, n, n], note: "Same shape: one softmax per row, per head.", tone: "n" },
    { id: "head-out", name: "head_i = A_i·V_i", axes: ["B", "h", "n", "d_v"], sizes: [batch, h, n, dV], note: "Each head's output rows.", tone: "dV" },
    { id: "concat", name: "Concat(head_1 … head_h)", axes: ["B", "n", "h·d_v"], sizes: [batch, n, h * dV], note: "Move h back and join the heads side by side: no numbers change.", tone: "dV" },
    { id: "wo", name: "W^O", axes: ["h·d_v", "d_model"], sizes: [h * dV, dModel], note: "Mixes the concatenated features back to d_model.", tone: "dModel" },
    { id: "out", name: "Output = Concat·W^O", axes: ["B", "n", "d_model"], sizes: [batch, n, dModel], note: "The same shape as X, so it can be added to X (the residual).", tone: "dModel" },
  ];
}

export interface ConfigView {
  config: ResolvedMultiHeadConfig;
  shapes: ShapeRow[];
  parameters: MultiHeadParameterCount;
  cost: MultiHeadAttentionCost;
  memory: MultiHeadMemoryEstimate;
  /** Whether lib/attention could build these matrices in the browser, and why not. */
  buildable: { ok: true } | { ok: false; reason: string };
  /** True when d_k = d_v = d_model / h (the usual choice). */
  standardWidths: boolean;
}

export function configView(state: ConfigState): Computed<ConfigView> {
  return compute(() => {
    const config = resolveMultiHeadConfig(configOf(state));
    let buildable: ConfigView["buildable"] = { ok: true };
    try {
      validateMultiHeadConfig(configOf(state));
      assertSequenceLength(state.n, "The sequence");
      assertEntries(state.heads * state.n, state.n, "The attention matrices of all heads");
    } catch (error) {
      if (!(error instanceof AttentionError)) throw error;
      buildable = { ok: false, reason: error.message };
    }
    return {
      config,
      shapes: shapeRows(config, state.n, state.batch),
      parameters: multiHeadParameterCount(configOf(state)),
      cost: multiHeadAttentionCost(state.n, configOf(state)),
      memory: multiHeadMemoryEstimate(state.n, configOf(state), { batch: state.batch, bytesPerValue: state.bytesPerValue }),
      buildable,
      standardWidths: config.dK * config.heads === config.dModel && config.dV * config.heads === config.dModel,
    };
  });
}

/** Most heads the browser library accepts (shown next to the heads field). */
export const BUILDABLE_HEADS = MAX_ATTENTION_HEADS;
