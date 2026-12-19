/** Explorer 2 (attention scores): edit Q and K, see Kᵀ and S = QKᵀ from lib/attention, inspect one cell. */
import { SCORES_PRESETS } from "../../../content/experiments/self-attention/presets";
import { transposeMatrix } from "../../../lib/attention/matrix";
import { calculateAttentionScores } from "../../../lib/attention/scores";
import { clampIndex, compute, editCell, resizeMatrix, type Computed } from "./matrix-edit";

export const DEFAULT_SCORES_PRESET = "lesson";
export const COUNTS = [1, 2, 3, 4, 5, 6] as const;
export const KEY_WIDTHS = [1, 2, 3, 4] as const;

export interface ScoresState {
  query: number[][];
  key: number[][];
  /** The selected score: query `row`, key `column`. */
  row: number;
  column: number;
  preset: string | null;
}

export type ScoresAction =
  | { type: "setCell"; matrix: "query" | "key"; row: number; column: number; raw: string }
  | { type: "setSize"; queries?: number; keys?: number; dK?: number }
  | { type: "select"; row: number; column: number }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

function fromPreset(id: string): ScoresState | null {
  const preset = SCORES_PRESETS.find((candidate) => candidate.id === id);
  if (!preset) return null;
  return { query: preset.query.map((row) => [...row]), key: preset.key.map((row) => [...row]), row: 0, column: Math.min(1, preset.key.length - 1), preset: id };
}

export const INITIAL_SCORES_STATE: ScoresState = fromPreset(DEFAULT_SCORES_PRESET) ?? { query: [[1]], key: [[1]], row: 0, column: 0, preset: null };

const allowed = (value: number | undefined, options: readonly number[]) => (value !== undefined && options.includes(value) ? value : undefined);

export function scoresReducer(state: ScoresState, action: ScoresAction): ScoresState {
  switch (action.type) {
    case "setCell": {
      const next = editCell(state[action.matrix], action.row, action.column, action.raw);
      return next ? { ...state, [action.matrix]: next, preset: null } : state;
    }
    case "setSize": {
      const queries = allowed(action.queries, COUNTS) ?? state.query.length;
      const keys = allowed(action.keys, COUNTS) ?? state.key.length;
      const dK = allowed(action.dK, KEY_WIDTHS) ?? state.query[0]?.length ?? 1;
      if (queries === state.query.length && keys === state.key.length && dK === state.query[0]?.length) return state;
      return {
        query: resizeMatrix(state.query, queries, dK),
        key: resizeMatrix(state.key, keys, dK),
        row: clampIndex(state.row, queries),
        column: clampIndex(state.column, keys),
        preset: null,
      };
    }
    case "select":
      if (!Number.isInteger(action.row) || action.row < 0 || action.row >= state.query.length) return state;
      if (!Number.isInteger(action.column) || action.column < 0 || action.column >= state.key.length) return state;
      return { ...state, row: action.row, column: action.column };
    case "loadPreset":
      return fromPreset(action.id) ?? state;
    case "reset":
      return INITIAL_SCORES_STATE;
  }
}

export interface ScoresView {
  keyTransposed: number[][];
  scores: number[][];
  /** For a square S: whether S[i][j] = S[j][i] for every pair. Null when S is not square. */
  symmetric: boolean | null;
  /** A pair whose two directions differ, to show the asymmetry. */
  asymmetricPair: { i: number; j: number } | null;
  /** The selected cell: the query row, the key row, and the score from the library. */
  working: { query: number[]; key: number[]; score: number };
}

export function scoresView(state: ScoresState): Computed<ScoresView> {
  return compute(() => {
    const scores = calculateAttentionScores(state.query, state.key);
    let symmetric: boolean | null = null;
    let asymmetricPair: { i: number; j: number } | null = null;
    if (scores.length === (scores[0]?.length ?? 0)) {
      symmetric = true;
      for (let i = 0; i < scores.length && symmetric; i++) {
        for (let j = i + 1; j < scores.length; j++) {
          if (scores[i]?.[j] !== scores[j]?.[i]) {
            symmetric = false;
            asymmetricPair = { i, j };
            break;
          }
        }
      }
    }
    return {
      keyTransposed: transposeMatrix(state.key),
      scores,
      symmetric,
      asymmetricPair,
      working: {
        query: [...(state.query[state.row] ?? [])],
        key: [...(state.key[state.column] ?? [])],
        score: scores[state.row]?.[state.column] ?? 0,
      },
    };
  });
}
