/**
 * Explorer 3 (one head, step by step). multiHeadAttention in lib/attention computes every head; this
 * module picks one head and one query and lays out each stage of that head's working:
 *
 *   Q_i, K_i, V_i → S_i = Q_i·K_i^T → × scale → + M (mask) → softmax → A_i → A_i·V_i → head_i
 *
 * The softmax working of a query row comes from softmaxWorking and the value contributions from
 * valueContributions, both in lib/attention. A fully masked row follows the library's documented
 * policy: weights 0, output 0, flagged in fullyMaskedRows; softmax is never called on it.
 */
import { identity, MAX_TOKENS, MODEL_WIDTH, packedWeights, sequence, type WeightSource } from "../../../content/experiments/multi-head-attention/presets";
import { productTerms } from "../../../content/multi-head-attention/derived";
import { valueContributions } from "../../../lib/attention/aggregation";
import { multiHeadAttention, type MultiHeadHeadResult, type MultiHeadResult } from "../../../lib/attention/multi-head";
import { softmaxWorking, type SoftmaxWorking } from "../../../lib/attention/softmax";
import { clampIndex, compute, resizeVector, type Computed } from "../self-attention/matrix-edit";

export const HEAD_COUNTS = [1, 2, 4] as const;
export type HeadCount = (typeof HEAD_COUNTS)[number];
export type MaskMode = "none" | "causal" | "padding" | "both";

export const MASK_MODES: readonly { value: MaskMode; label: string; description: string }[] = [
  { value: "none", label: "No mask", description: "Every query may attend to every key." },
  { value: "causal", label: "Causal", description: "Query i may attend only to keys j ≤ i (itself and earlier tokens)." },
  { value: "padding", label: "Padding", description: "Keys marked as padding are blocked for every query." },
  { value: "both", label: "Causal + padding", description: "A key is allowed only if both masks allow it (logical AND)." },
];

/** The stages of one head's attention, in order. */
export const HEAD_STAGES = [
  { id: "qkv", label: "Q_i, K_i, V_i: this head's slices" },
  { id: "scores", label: "S_i = Q_i·K_i^T: compare query and keys" },
  { id: "scaled", label: "× scale = 1/√d_k" },
  { id: "masked", label: "+ M: blocked keys become −∞" },
  { id: "softmax", label: "softmax: subtract the maximum, exponentiate, normalise" },
  { id: "weights", label: "A_i: the attention weights" },
  { id: "weighted", label: "w_j·v_j: weight each value row" },
  { id: "output", label: "head_i = Σⱼ w_j·v_j: this head's output" },
] as const;
export type HeadStageId = (typeof HEAD_STAGES)[number]["id"];

export interface HeadState {
  n: number;
  heads: HeadCount;
  source: WeightSource;
  head: number;
  query: number;
  mask: MaskMode;
  /** true = real token, false = padding (used by the padding masks). */
  padding: boolean[];
  preset: string | null;
}

export interface HeadPreset {
  id: string;
  label: string;
  description: string;
  state: Omit<HeadState, "preset">;
}

export const HEAD_PRESETS: readonly HeadPreset[] = [
  {
    id: "lesson",
    label: "Lesson example",
    description: "The Learn lesson's three tokens, two heads and hand-made weights. Head 2, query t₀: the scores [2, 1, 1] from the lesson.",
    state: { n: 3, heads: 2, source: "lesson", head: 1, query: 0, mask: "none", padding: [true, true, true] },
  },
  {
    id: "causal",
    label: "Causal, 6 tokens",
    description: "Six tokens with a causal mask: query t₃ may see only t₀ … t₃. Synthetic weights (seed 11), four heads.",
    state: { n: 6, heads: 4, source: "synthetic-a", head: 0, query: 3, mask: "causal", padding: [true, true, true, true, true, true] },
  },
  {
    id: "padded",
    label: "Right padding",
    description: "Five tokens, the last two padding: no query attends to t₃ or t₄.",
    state: { n: 5, heads: 2, source: "lesson", head: 0, query: 1, mask: "padding", padding: [true, true, true, false, false] },
  },
  {
    id: "fully-masked",
    label: "Fully masked row",
    description: "Left padding plus a causal mask: query t₀ may attend only to t₀, which is padding, so it has no valid key at all.",
    state: { n: 4, heads: 2, source: "lesson", head: 0, query: 0, mask: "both", padding: [false, true, true, true] },
  },
];

const fromPreset = (id: string): HeadState | null => {
  const preset = HEAD_PRESETS.find((candidate) => candidate.id === id);
  return preset ? { ...preset.state, padding: [...preset.state.padding], preset: id } : null;
};

export const INITIAL_HEAD_STATE: HeadState = fromPreset("lesson") ?? {
  n: 3,
  heads: 2,
  source: "lesson",
  head: 0,
  query: 0,
  mask: "none",
  padding: [true, true, true],
  preset: null,
};

export type HeadAction =
  | { type: "setLength"; n: number }
  | { type: "setHeads"; heads: HeadCount }
  | { type: "setSource"; source: WeightSource }
  | { type: "selectHead"; head: number }
  | { type: "selectQuery"; query: number }
  | { type: "setMask"; mask: MaskMode }
  | { type: "togglePadding"; index: number }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

export function headReducer(state: HeadState, action: HeadAction): HeadState {
  switch (action.type) {
    case "setLength": {
      if (!Number.isInteger(action.n) || action.n < 1 || action.n > MAX_TOKENS || action.n === state.n) return state;
      return { ...state, n: action.n, padding: resizeVector(state.padding, action.n, true), query: clampIndex(state.query, action.n), preset: null };
    }
    case "setHeads":
      if (!(HEAD_COUNTS as readonly number[]).includes(action.heads) || action.heads === state.heads) return state;
      return { ...state, heads: action.heads, head: clampIndex(state.head, action.heads), preset: null };
    case "setSource":
      return action.source === state.source ? state : { ...state, source: action.source, preset: null };
    case "selectHead":
      return Number.isInteger(action.head) && action.head >= 0 && action.head < state.heads ? { ...state, head: action.head } : state;
    case "selectQuery":
      return Number.isInteger(action.query) && action.query >= 0 && action.query < state.n ? { ...state, query: action.query } : state;
    case "setMask":
      return MASK_MODES.some((m) => m.value === action.mask) && action.mask !== state.mask ? { ...state, mask: action.mask, preset: null } : state;
    case "togglePadding":
      if (!Number.isInteger(action.index) || action.index < 0 || action.index >= state.n) return state;
      return { ...state, padding: state.padding.map((real, i) => (i === action.index ? !real : real)), preset: null };
    case "loadPreset":
      return fromPreset(action.id) ?? state;
    case "reset":
      return INITIAL_HEAD_STATE;
  }
}

/** The attention options for a mask mode: the same options reach every head. */
export function maskOptions(mask: MaskMode, padding: readonly boolean[]): { causal?: boolean; keyPadding?: boolean[] } {
  const usePadding = (mask === "padding" || mask === "both") && padding.includes(false);
  return { ...(mask === "causal" || mask === "both" ? { causal: true } : {}), ...(usePadding ? { keyPadding: [...padding] } : {}) };
}

/** Runs the whole layer on the d_model = 8 sequence; W_O = I (this explorer looks inside one head). */
export function runSequence(n: number, heads: number, source: WeightSource, options: Parameters<typeof multiHeadAttention>[3] = {}): MultiHeadResult {
  return multiHeadAttention(sequence(n), { ...packedWeights(source), wo: identity(MODEL_WIDTH) }, { dModel: MODEL_WIDTH, heads }, options);
}

export interface HeadView {
  result: MultiHeadResult;
  head: MultiHeadHeadResult;
  query: number;
  /** q · k_j written out term by term, per key: terms[j][c] = q[c] · k_j[c]. */
  scoreTerms: number[][];
  /** The selected query's softmax working, or null when the row is fully masked (softmax is skipped). */
  softmax: SoftmaxWorking | null;
  /** w_j · v_j for every key j: summing the rows gives the output row. */
  contributions: number[][];
  fullyMasked: boolean;
}

export function headView(state: HeadState): Computed<HeadView> {
  return compute(() => {
    const result = runSequence(state.n, state.heads, state.source, maskOptions(state.mask, state.padding));
    const head = result.heads[clampIndex(state.head, state.heads)] ?? (result.heads[0] as MultiHeadHeadResult);
    const query = clampIndex(state.query, state.n);
    const scoredQuery = head.rotatedQuery ?? head.query;
    const scoredKey = head.rotatedKey ?? head.key;
    const queryRow = [scoredQuery[query] ?? []];
    const fullyMasked = head.fullyMaskedRows[query] ?? false;
    return {
      result,
      head,
      query,
      scoreTerms: scoredKey.map((key) => productTerms(queryRow, key.map((v) => [v]))[0]?.[0] ?? []),
      softmax: fullyMasked ? null : softmaxWorking(head.maskedScores[query] ?? []),
      contributions: valueContributions(head.weights[query] ?? [], head.value),
      fullyMasked,
    };
  });
}
