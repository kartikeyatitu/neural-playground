/**
 * Presets for the Positional Encoding Lab. Token vectors, queries and keys are hand-made
 * educational values (content/positional-encoding/example-data.ts), not trained parameters.
 */
import type { OrderVocabularyToken } from "../../positional-encoding/example-data";

export interface OrderPreset {
  id: string;
  label: string;
  tokens: readonly OrderVocabularyToken[];
}

export const ORDER_PRESETS: readonly OrderPreset[] = [
  { id: "dog-bites-man", label: "dog bites man", tokens: ["dog", "bites", "man"] },
  { id: "man-bites-dog", label: "man bites dog", tokens: ["man", "bites", "dog"] },
  { id: "repeated", label: "the dog bites the man", tokens: ["the", "dog", "bites", "the", "man"] },
  { id: "six", label: "the big dog bites the man", tokens: ["the", "big", "dog", "bites", "the", "man"] },
];

export interface RopePreset {
  id: string;
  label: string;
  /** 8 coordinates; the explorer uses the first d. */
  query: readonly number[];
  key: readonly number[];
}

export const ROPE_PRESETS: readonly RopePreset[] = [
  { id: "lesson", label: "Lesson example", query: [1, 0.5, 0.2, -0.4, 0.6, 0.3, -0.5, 0.8], key: [0.8, 0.6, -0.3, 0.5, 0.4, -0.7, 0.9, 0.1] },
  { id: "same", label: "q = k", query: [1, 0, 1, 0, 1, 0, 1, 0], key: [1, 0, 1, 0, 1, 0, 1, 0] },
  { id: "perpendicular", label: "Perpendicular pairs", query: [1, 0, 1, 0, 1, 0, 1, 0], key: [0, 1, 0, 1, 0, 1, 0, 1] },
];
export const DEFAULT_ROPE_PRESET_ID = "lesson";
