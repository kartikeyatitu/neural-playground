/**
 * State for the Positional Encoding Lab explorers, as pure reducers (no React). Every limit is
 * enforced here, so an explorer can never ask the maths for something it cannot draw.
 * The maths itself lives in lib/positional.
 */
import { EXAMPLE_POSITIONS, EXAMPLE_VOCABULARY } from "../../../content/embeddings/example-data";
import { ORDER_PRESETS } from "../../../content/experiments/positional-encoding/presets";
import { ORDER_VOCABULARY, type OrderVocabularyToken } from "../../../content/positional-encoding/example-data";
import { clampInteger, parseCellValue } from "../../../lib/embeddings/table";
import { createLearnedPositionTable } from "../../../lib/positional/learned";

// ── 1. Sequence order ────────────────────────────────────────────────────────

export const MAX_ORDER_TOKENS = 6;

/** How sequence B is made from sequence A. */
export type ReorderKind = "reverse" | "swap-ends" | "rotate";
export type PositionSource = "sinusoidal" | "learned";

export interface OrderState {
  tokens: readonly OrderVocabularyToken[];
  reorder: ReorderKind;
  positions: PositionSource;
}

export type OrderAction =
  | { type: "append"; token: OrderVocabularyToken }
  | { type: "removeAt"; index: number }
  | { type: "move"; index: number; by: -1 | 1 }
  | { type: "loadPreset"; id: string }
  | { type: "setReorder"; reorder: ReorderKind }
  | { type: "setPositions"; positions: PositionSource }
  | { type: "reset" };

export const INITIAL_ORDER_STATE: OrderState = { tokens: ["dog", "bites", "man"], reorder: "reverse", positions: "sinusoidal" };

/** order[k] = which position of A supplies position k of B. */
export function reorderIndices(kind: ReorderKind, length: number): number[] {
  const identity = Array.from({ length }, (_, i) => i);
  if (length < 2) return identity;
  switch (kind) {
    case "reverse":
      return identity.reverse();
    case "swap-ends":
      return [length - 1, ...identity.slice(1, -1), 0];
    case "rotate":
      return [...identity.slice(1), 0];
  }
}

export function orderReducer(state: OrderState, action: OrderAction): OrderState {
  switch (action.type) {
    case "append":
      if (state.tokens.length >= MAX_ORDER_TOKENS || !ORDER_VOCABULARY.includes(action.token)) return state;
      return { ...state, tokens: [...state.tokens, action.token] };
    case "removeAt":
      if (state.tokens.length <= 1 || !Number.isInteger(action.index) || action.index < 0 || action.index >= state.tokens.length) return state;
      return { ...state, tokens: state.tokens.filter((_, i) => i !== action.index) };
    case "move": {
      const to = action.index + action.by;
      if (!Number.isInteger(action.index) || action.index < 0 || action.index >= state.tokens.length || to < 0 || to >= state.tokens.length) return state;
      const tokens = [...state.tokens];
      [tokens[action.index], tokens[to]] = [tokens[to] as OrderVocabularyToken, tokens[action.index] as OrderVocabularyToken];
      return { ...state, tokens };
    }
    case "loadPreset": {
      const preset = ORDER_PRESETS.find((candidate) => candidate.id === action.id);
      return preset ? { ...state, tokens: preset.tokens } : state;
    }
    case "setReorder":
      return { ...state, reorder: action.reorder };
    case "setPositions":
      return { ...state, positions: action.positions };
    case "reset":
      return INITIAL_ORDER_STATE;
  }
}

// ── 2. Sinusoidal matrix ─────────────────────────────────────────────────────

export const SINUSOIDAL_LIMITS = { length: { min: 1, max: 64 }, d: { min: 2, max: 64 } } as const;

export interface SinusoidalState {
  length: number;
  d: number;
  position: number;
  dimension: number;
}

export type SinusoidalAction =
  | { type: "setLength"; value: number }
  | { type: "setD"; value: number }
  | { type: "setPosition"; value: number }
  | { type: "setDimension"; value: number }
  | { type: "selectCell"; position: number; dimension: number }
  | { type: "reset" };

export const INITIAL_SINUSOIDAL_STATE: SinusoidalState = { length: 32, d: 16, position: 3, dimension: 2 };

export function sinusoidalReducer(state: SinusoidalState, action: SinusoidalAction): SinusoidalState {
  switch (action.type) {
    case "setLength": {
      if (!Number.isFinite(action.value)) return state;
      const length = clampInteger(action.value, SINUSOIDAL_LIMITS.length.min, SINUSOIDAL_LIMITS.length.max);
      return { ...state, length, position: Math.min(state.position, length - 1) };
    }
    case "setD": {
      if (!Number.isFinite(action.value)) return state;
      const d = clampInteger(action.value, SINUSOIDAL_LIMITS.d.min, SINUSOIDAL_LIMITS.d.max);
      return { ...state, d, dimension: Math.min(state.dimension, d - 1) };
    }
    case "setPosition":
      return Number.isFinite(action.value) ? { ...state, position: clampInteger(action.value, 0, state.length - 1) } : state;
    case "setDimension":
      return Number.isFinite(action.value) ? { ...state, dimension: clampInteger(action.value, 0, state.d - 1) } : state;
    case "selectCell":
      return sinusoidalReducer(sinusoidalReducer(state, { type: "setPosition", value: action.position }), {
        type: "setDimension",
        value: action.dimension,
      });
    case "reset":
      return INITIAL_SINUSOIDAL_STATE;
  }
}

// ── 3. Frequencies ───────────────────────────────────────────────────────────

export const FREQUENCY_LIMITS = { d: { min: 2, max: 128 }, span: { min: 8, max: 200 }, compared: 3 } as const;

export interface FrequencyState {
  /** Even, so every dimension has a sine/cosine partner. */
  d: number;
  /** Dimensions drawn on the chart, 1 to 3; `focus` is the one described in detail. */
  selected: readonly number[];
  focus: number;
  /** Positions 0 … span shown on the chart. */
  span: number;
}

export type FrequencyAction =
  | { type: "setD"; value: number }
  | { type: "setSpan"; value: number }
  | { type: "toggle"; dimension: number }
  | { type: "focus"; dimension: number }
  | { type: "reset" };

export const INITIAL_FREQUENCY_STATE: FrequencyState = { d: 16, selected: [0, 4], focus: 0, span: 64 };

export function frequencyReducer(state: FrequencyState, action: FrequencyAction): FrequencyState {
  switch (action.type) {
    case "setD": {
      if (!Number.isFinite(action.value)) return state;
      const d = clampInteger(action.value / 2, FREQUENCY_LIMITS.d.min / 2, FREQUENCY_LIMITS.d.max / 2) * 2;
      const kept = state.selected.filter((dimension) => dimension < d);
      const selected = kept.length > 0 ? kept : [0];
      return { ...state, d, selected, focus: selected.includes(state.focus) ? state.focus : (selected[0] ?? 0) };
    }
    case "setSpan":
      return Number.isFinite(action.value) ? { ...state, span: clampInteger(action.value, FREQUENCY_LIMITS.span.min, FREQUENCY_LIMITS.span.max) } : state;
    case "toggle": {
      const { dimension } = action;
      if (!Number.isInteger(dimension) || dimension < 0 || dimension >= state.d) return state;
      if (state.selected.includes(dimension)) {
        if (state.selected.length === 1) return state; // always keep one
        const selected = state.selected.filter((value) => value !== dimension);
        return { ...state, selected, focus: state.focus === dimension ? (selected[0] ?? 0) : state.focus };
      }
      if (state.selected.length >= FREQUENCY_LIMITS.compared) return state;
      return { ...state, selected: [...state.selected, dimension], focus: dimension };
    }
    case "focus":
      return state.selected.includes(action.dimension) ? { ...state, focus: action.dimension } : state;
    case "reset":
      return INITIAL_FREQUENCY_STATE;
  }
}

// ── 4. Learned position table ────────────────────────────────────────────────

/** Positions offered beyond the 5-row table, to show what happens past its end. */
export const LEARNED_MAX_POSITION = 7;
export const LEARNED_CELL_LIMIT = 1;
const LEARNED_ROWS = EXAMPLE_POSITIONS.length;
const LEARNED_D = EXAMPLE_POSITIONS[0]?.length ?? 4;

export interface LearnedState {
  source: "example" | "random";
  seed: number;
  table: readonly (readonly number[])[];
  /** Token ID in the Embeddings example vocabulary (never 0, the padding row). */
  token: number;
  position: number;
  compareSinusoidal: boolean;
}

export type LearnedAction =
  | { type: "setCell"; row: number; column: number; raw: string }
  | { type: "setToken"; id: number }
  | { type: "setPosition"; value: number }
  | { type: "loadExample" }
  | { type: "randomise" }
  | { type: "toggleCompare" }
  | { type: "reset" };

export const INITIAL_LEARNED_STATE: LearnedState = {
  source: "example",
  seed: 1,
  table: EXAMPLE_POSITIONS,
  token: 2,
  position: 1,
  compareSinusoidal: true,
};

export function learnedReducer(state: LearnedState, action: LearnedAction): LearnedState {
  switch (action.type) {
    case "setCell": {
      const value = parseCellValue(action.raw, LEARNED_CELL_LIMIT);
      const row = state.table[action.row];
      if (value === null || !row || row[action.column] === undefined || row[action.column] === value) return state;
      const table = state.table.map((cells, r) => (r === action.row ? cells.map((cell, c) => (c === action.column ? value : cell)) : cells));
      return { ...state, table };
    }
    case "setToken":
      return Number.isInteger(action.id) && action.id > 0 && action.id < EXAMPLE_VOCABULARY.length ? { ...state, token: action.id } : state;
    case "setPosition":
      return Number.isFinite(action.value) ? { ...state, position: clampInteger(action.value, 0, LEARNED_MAX_POSITION) } : state;
    case "loadExample":
      return { ...state, source: "example", table: EXAMPLE_POSITIONS };
    case "randomise": {
      const seed = state.source === "random" ? state.seed + 1 : state.seed;
      return { ...state, source: "random", seed, table: createLearnedPositionTable(LEARNED_ROWS, LEARNED_D, seed) };
    }
    case "toggleCompare":
      return { ...state, compareSinusoidal: !state.compareSinusoidal };
    case "reset":
      return INITIAL_LEARNED_STATE;
  }
}

// ── 6. Method comparison ─────────────────────────────────────────────────────

export const COMPARE_LIMITS = { position: 7, shift: 6 } as const;

export interface CompareState {
  /** Token IDs in the Embeddings example vocabulary. */
  first: number;
  second: number;
  i: number;
  j: number;
  shift: number;
}

export type CompareAction =
  | { type: "setToken"; slot: "first" | "second"; id: number }
  | { type: "setPosition"; slot: "i" | "j"; value: number }
  | { type: "setShift"; value: number }
  | { type: "reset" };

export const INITIAL_COMPARE_STATE: CompareState = { first: 1, second: 3, i: 0, j: 1, shift: 2 };

export function compareReducer(state: CompareState, action: CompareAction): CompareState {
  switch (action.type) {
    case "setToken":
      return Number.isInteger(action.id) && action.id > 0 && action.id < EXAMPLE_VOCABULARY.length ? { ...state, [action.slot]: action.id } : state;
    case "setPosition":
      return Number.isFinite(action.value) ? { ...state, [action.slot]: clampInteger(action.value, 0, COMPARE_LIMITS.position) } : state;
    case "setShift":
      return Number.isFinite(action.value) ? { ...state, shift: clampInteger(action.value, 0, COMPARE_LIMITS.shift) } : state;
    case "reset":
      return INITIAL_COMPARE_STATE;
  }
}
