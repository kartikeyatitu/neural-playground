/**
 * Explorer 4 (comparing heads). The heads' weights come from multiHeadAttention in lib/attention;
 * this module only measures them: entropy per row (weightEntropy) and |A_a − A_b| between heads
 * (absoluteDifference). The measures describe these synthetic or hand-made weights only. They do not
 * say what a head “does”, and trained models' heads cannot be read off from them either.
 */
import { COMPARE_PRESETS, MAX_TOKENS, type WeightSource } from "../../../content/experiments/multi-head-attention/presets";
import { absoluteDifference, weightEntropy } from "../../../content/multi-head-attention/derived";
import type { MultiHeadResult } from "../../../lib/attention/multi-head";
import { clampIndex, compute, type Computed } from "../self-attention/matrix-edit";
import { HEAD_COUNTS, runSequence, type HeadCount } from "./head-state";

export interface CompareState {
  n: number;
  heads: HeadCount;
  source: WeightSource;
  causal: boolean;
  query: number;
  /** The two heads compared in detail. */
  headA: number;
  headB: number;
  preset: string | null;
}

const fromPreset = (id: string): CompareState | null => {
  const preset = COMPARE_PRESETS.find((candidate) => candidate.id === id);
  if (!preset || !(HEAD_COUNTS as readonly number[]).includes(preset.heads)) return null;
  return { n: preset.n, heads: preset.heads as HeadCount, source: preset.source, causal: false, query: 0, headA: 0, headB: 1 % preset.heads, preset: id };
};

export const INITIAL_COMPARE_STATE: CompareState = fromPreset("lesson") ?? { n: 3, heads: 2, source: "lesson", causal: false, query: 0, headA: 0, headB: 1, preset: null };

export type CompareAction =
  | { type: "setLength"; n: number }
  | { type: "setHeads"; heads: HeadCount }
  | { type: "setSource"; source: WeightSource }
  | { type: "setCausal"; causal: boolean }
  | { type: "selectQuery"; query: number }
  | { type: "selectPair"; headA: number; headB: number }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

export function compareReducer(state: CompareState, action: CompareAction): CompareState {
  switch (action.type) {
    case "setLength":
      if (!Number.isInteger(action.n) || action.n < 2 || action.n > MAX_TOKENS || action.n === state.n) return state;
      return { ...state, n: action.n, query: clampIndex(state.query, action.n), preset: null };
    case "setHeads": {
      if (!(HEAD_COUNTS as readonly number[]).includes(action.heads) || action.heads === state.heads) return state;
      const headA = clampIndex(state.headA, action.heads);
      const headB = clampIndex(state.headB, action.heads);
      return { ...state, heads: action.heads, headA, headB: headB === headA ? (headA + 1) % action.heads : headB, preset: null };
    }
    case "setSource":
      return action.source === state.source ? state : { ...state, source: action.source, preset: null };
    case "setCausal":
      return action.causal === state.causal ? state : { ...state, causal: action.causal, preset: null };
    case "selectQuery":
      return Number.isInteger(action.query) && action.query >= 0 && action.query < state.n ? { ...state, query: action.query } : state;
    case "selectPair": {
      const valid = (h: number) => Number.isInteger(h) && h >= 0 && h < state.heads;
      return valid(action.headA) && valid(action.headB) ? { ...state, headA: action.headA, headB: action.headB } : state;
    }
    case "loadPreset":
      return fromPreset(action.id) ?? state;
    case "reset":
      return INITIAL_COMPARE_STATE;
  }
}

export interface CompareView {
  result: MultiHeadResult;
  /** entropy[h][i]: bits of head h's weights for query i (0 = all on one key; log₂ of the allowed keys = spread evenly). */
  entropy: number[][];
  /** The largest possible entropy for each query: log₂(number of keys it may attend to). */
  maxEntropy: number[];
  /** meanDifference[a][b]: the mean of |A_a − A_b| over every cell (0 = identical patterns). */
  meanDifference: number[][];
  /** |A_headA − A_headB| cell by cell. */
  difference: number[][];
  /** For each query: the key with the most weight in each head. */
  topKey: number[][];
}

const mean = (rows: readonly (readonly number[])[]) => {
  const all = rows.flat();
  return all.length === 0 ? 0 : all.reduce((sum, v) => sum + v, 0) / all.length;
};

export function compareView(state: CompareState): Computed<CompareView> {
  return compute(() => {
    const result = runSequence(state.n, state.heads, state.source, state.causal ? { causal: true } : {});
    const weights = result.heads.map((head) => head.weights);
    const allowedCounts = (result.heads[0]?.allowed ?? []).map((row) => row.filter(Boolean).length);
    return {
      result,
      entropy: weights.map((rows) => rows.map((row) => weightEntropy(row))),
      maxEntropy: allowedCounts.map((count) => (count > 0 ? Math.log2(count) : 0)),
      meanDifference: weights.map((a) => weights.map((b) => mean(absoluteDifference(a, b)))),
      difference: absoluteDifference(weights[clampIndex(state.headA, state.heads)] ?? [[0]], weights[clampIndex(state.headB, state.heads)] ?? [[0]]),
      topKey: weights.map((rows) => rows.map((row) => row.reduce((best, w, j) => (w > (row[best] ?? -1) ? j : best), 0))),
    };
  });
}
