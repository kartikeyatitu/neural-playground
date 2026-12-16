/**
 * State for the RoPE explorer as a pure reducer. Coordinates stay within ±COORDINATE_LIMIT, so
 * every rotated pair (length at most 2√2) fits the fixed ±3 plot.
 */
import { DEFAULT_ROPE_PRESET_ID, ROPE_PRESETS } from "../../../content/experiments/positional-encoding/presets";
import { clampInteger, parseCellValue } from "../../../lib/embeddings/table";
import type { RopePairing } from "../../../lib/positional/rope";

export const COORDINATE_LIMIT = 2;
export const ROPE_DIMENSIONS = [2, 4, 6, 8] as const;
export type RopeDimension = (typeof ROPE_DIMENSIONS)[number];
/** Bases offered: the standard 10000, and smaller ones that make slow pairs turn visibly. */
export const ROPE_BASES = [10_000, 100, 10] as const;
export type RopeBase = (typeof ROPE_BASES)[number];
export const MAX_ROPE_POSITION = 4096;
export const MAX_SHIFT = 1000;

export interface RopeState {
  d: RopeDimension;
  query: readonly number[];
  key: readonly number[];
  m: number;
  n: number;
  /** Common shift added to both positions in the invariance check. */
  shift: number;
  base: RopeBase;
  pairing: RopePairing;
  /** The pair drawn in the 2D plot. */
  pair: number;
  preset: string | null;
}

export type RopeAction =
  | { type: "setCoordinate"; vector: "query" | "key"; index: number; raw: string }
  | { type: "setPosition"; which: "m" | "n"; value: number }
  | { type: "setShift"; value: number }
  | { type: "setD"; d: number }
  | { type: "setBase"; base: number }
  | { type: "setPairing"; pairing: RopePairing }
  | { type: "setPair"; pair: number }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

const presetVectors = (id: string, d: number) => {
  const preset = ROPE_PRESETS.find((candidate) => candidate.id === id);
  return preset ? { query: preset.query.slice(0, d), key: preset.key.slice(0, d) } : null;
};

const INITIAL_D: RopeDimension = 4;
const initialVectors = presetVectors(DEFAULT_ROPE_PRESET_ID, INITIAL_D) ?? { query: [1, 0, 0, 0], key: [1, 0, 0, 0] };

export const INITIAL_ROPE_STATE: RopeState = {
  d: INITIAL_D,
  ...initialVectors,
  m: 2,
  n: 5,
  shift: 10,
  base: 10_000,
  pairing: "interleaved",
  pair: 0,
  preset: DEFAULT_ROPE_PRESET_ID,
};

/** Keeps the first coordinates and fills new ones from the preset (or the default preset). */
function resize(vector: readonly number[], fill: readonly number[], d: number): number[] {
  return Array.from({ length: d }, (_, i) => vector[i] ?? fill[i] ?? 0);
}

export function ropeReducer(state: RopeState, action: RopeAction): RopeState {
  switch (action.type) {
    case "setCoordinate": {
      const value = parseCellValue(action.raw, COORDINATE_LIMIT);
      const vector = state[action.vector];
      if (value === null || !Number.isInteger(action.index) || vector[action.index] === undefined || vector[action.index] === value) return state;
      return { ...state, [action.vector]: vector.map((x, i) => (i === action.index ? value : x)), preset: null };
    }
    case "setPosition":
      return Number.isFinite(action.value) ? { ...state, [action.which]: clampInteger(action.value, 0, MAX_ROPE_POSITION) } : state;
    case "setShift":
      return Number.isFinite(action.value) ? { ...state, shift: clampInteger(action.value, 0, MAX_SHIFT) } : state;
    case "setD": {
      const d = ROPE_DIMENSIONS.find((value) => value === action.d);
      if (d === undefined || d === state.d) return state;
      const fill = presetVectors(state.preset ?? DEFAULT_ROPE_PRESET_ID, 8) ?? { query: [], key: [] };
      return {
        ...state,
        d,
        query: resize(state.query, fill.query, d),
        key: resize(state.key, fill.key, d),
        pair: Math.min(state.pair, d / 2 - 1),
      };
    }
    case "setBase": {
      const base = ROPE_BASES.find((value) => value === action.base);
      return base === undefined ? state : { ...state, base };
    }
    case "setPairing":
      return action.pairing === "interleaved" || action.pairing === "split-half" ? { ...state, pairing: action.pairing } : state;
    case "setPair":
      return Number.isInteger(action.pair) && action.pair >= 0 && action.pair < state.d / 2 ? { ...state, pair: action.pair } : state;
    case "loadPreset": {
      const vectors = presetVectors(action.id, state.d);
      return vectors ? { ...state, ...vectors, preset: action.id } : state;
    }
    case "reset":
      return INITIAL_ROPE_STATE;
  }
}

/** Positions for the invariance table: the current pair moved together by several shifts. */
export function shiftRows(state: Pick<RopeState, "m" | "n" | "shift">): { m: number; n: number; shift: number }[] {
  const shifts = [0, state.shift, 10, 100, 1000].filter((s, i, all) => all.indexOf(s) === i).sort((a, b) => a - b);
  return shifts.map((shift) => ({ m: state.m + shift, n: state.n + shift, shift }));
}
