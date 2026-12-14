import {
  DEFAULT_SIMILARITY_PRESET,
  SIMILARITY_PRESETS,
  type SimilarityPresetId,
} from "../../../content/experiments/embeddings/similarity-presets";
import { EXAMPLE_VOCABULARY } from "../../../content/embeddings/example-data";
import { canScale } from "../../../lib/embeddings/similarity";
import { parseCellValue } from "../../../lib/embeddings/table";

/**
 * State for the Similarity explorer as a pure reducer. Both vectors are 2D and every
 * coordinate stays within ±COORDINATE_LIMIT, so they always fit the fixed plot.
 */

export const COORDINATE_LIMIT = 5;

/** Scale factors offered for B: double, halve, flip. */
export const SCALE_FACTORS = [2, 0.5, -1] as const;
export type ScaleFactor = (typeof SCALE_FACTORS)[number];

/** Token IDs the Beyond 2D comparison can pick: every vocabulary row except <pad> (a zero row). */
export const COMPARABLE_IDS: readonly number[] = EXAMPLE_VOCABULARY.map((_, id) => id).filter((id) => id !== 0);

export interface SimilarityState {
  a: readonly [number, number];
  b: readonly [number, number];
  /** The preset currently shown, or null once a coordinate has been edited by hand. */
  preset: SimilarityPresetId | null;
  showProjection: boolean;
  /** Two token IDs compared in all four dimensions (default “cat” and “and”). */
  compare: readonly [number, number];
}

export type SimilarityAction =
  | { type: "setCoordinate"; vector: "a" | "b"; index: 0 | 1; raw: string }
  | { type: "loadPreset"; id: SimilarityPresetId }
  | { type: "scaleB"; factor: ScaleFactor }
  | { type: "toggleProjection" }
  | { type: "setCompare"; slot: 0 | 1; id: number }
  | { type: "reset" };

export const INITIAL_SIMILARITY_STATE: SimilarityState = {
  a: DEFAULT_SIMILARITY_PRESET.a,
  b: DEFAULT_SIMILARITY_PRESET.b,
  preset: DEFAULT_SIMILARITY_PRESET.id,
  showProjection: false,
  compare: [2, 6],
};

const withCoordinate = (v: readonly [number, number], index: 0 | 1, value: number): readonly [number, number] =>
  index === 0 ? [value, v[1]] : [v[0], value];

export function similarityReducer(state: SimilarityState, action: SimilarityAction): SimilarityState {
  switch (action.type) {
    case "setCoordinate": {
      if (action.index !== 0 && action.index !== 1) return state;
      const value = parseCellValue(action.raw, COORDINATE_LIMIT);
      if (value === null) return state; // half-typed or invalid: keep the last valid value
      const current = state[action.vector];
      if (current[action.index] === value) return state;
      return { ...state, [action.vector]: withCoordinate(current, action.index, value), preset: null };
    }
    case "loadPreset": {
      const preset = SIMILARITY_PRESETS.find((candidate) => candidate.id === action.id);
      return preset ? { ...state, a: preset.a, b: preset.b, preset: preset.id } : state;
    }
    case "scaleB": {
      if (!canScale(state.b, action.factor, COORDINATE_LIMIT)) return state;
      return { ...state, b: [state.b[0] * action.factor, state.b[1] * action.factor], preset: null };
    }
    case "toggleProjection":
      return { ...state, showProjection: !state.showProjection };
    case "setCompare": {
      if (!COMPARABLE_IDS.includes(action.id)) return state;
      const compare: readonly [number, number] =
        action.slot === 0 ? [action.id, state.compare[1]] : [state.compare[0], action.id];
      return { ...state, compare };
    }
    case "reset":
      return INITIAL_SIMILARITY_STATE;
  }
}
