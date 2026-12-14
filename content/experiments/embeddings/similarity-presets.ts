import type { Relation } from "../../../lib/embeddings/similarity";

/**
 * Starting vectors for the Similarity explorer. Each preset states what it demonstrates and
 * the result it must produce; tests check every claim against the calculation.
 * All coordinates stay within the plot's ±5 range.
 */
export type SimilarityPresetId =
  | "start"
  | "same"
  | "scaled"
  | "similar"
  | "perpendicular"
  | "dissimilar"
  | "opposite"
  | "zero";

export interface SimilarityPreset {
  id: SimilarityPresetId;
  label: string;
  a: readonly [number, number];
  b: readonly [number, number];
  /** The relation the preset demonstrates, or "undefined" when the cosine is undefined. */
  shows: Relation | "undefined";
}

export const SIMILARITY_PRESETS: readonly SimilarityPreset[] = [
  { id: "start", label: "Starting point", a: [1, 3], b: [3, 1], shows: "acute" },
  { id: "same", label: "Same direction", a: [2, 1], b: [2, 1], shows: "same-direction" },
  { id: "scaled", label: "Same direction, different length", a: [1, 2], b: [2, 4], shows: "same-direction" },
  { id: "similar", label: "Similar direction", a: [3, 1], b: [3, 2], shows: "acute" },
  { id: "perpendicular", label: "Perpendicular", a: [1, 3], b: [3, -1], shows: "perpendicular" },
  { id: "dissimilar", label: "Dissimilar direction", a: [3, 1], b: [-3, 1], shows: "obtuse" },
  { id: "opposite", label: "Opposite", a: [2, 1], b: [-2, -1], shows: "opposite" },
  { id: "zero", label: "Zero vector", a: [1, 3], b: [0, 0], shows: "undefined" },
];

export const DEFAULT_SIMILARITY_PRESET: SimilarityPreset = SIMILARITY_PRESETS[0] ?? {
  id: "start",
  label: "Starting point",
  a: [1, 3],
  b: [3, 1],
  shows: "acute",
};
