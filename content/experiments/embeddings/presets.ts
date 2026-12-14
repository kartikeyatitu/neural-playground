/**
 * Example sentences for the Embedding Lookup Explorer. All use the toy vocabulary in
 * content/embeddings/example-data.ts; each one demonstrates one idea.
 */
export interface LookupPreset {
  id: string;
  label: string;
  /** What the example demonstrates. */
  focus: string;
  text: string;
}

export const LOOKUP_PRESETS: readonly LookupPreset[] = [
  { id: "repeated", label: "Repeated token", focus: "“the” twice, one row", text: "the cat and the dog" },
  { id: "case", label: "Capital letters", focus: "This toy lowercases", text: "The dog ran and THE cat sat" },
  { id: "unknown", label: "Unknown words", focus: "No row to look up", text: "the cat sat on the mat." },
  { id: "same", label: "One token, three times", focus: "Identical vectors", text: "dog dog dog" },
];

export const DEFAULT_LOOKUP_TEXT = "the cat and the dog";

/**
 * Row labels for the Matrix size explorer: the example vocabulary first, then extra toy
 * tokens for rows added beyond it. Twelve covers the explorer's largest V.
 */
export const EXTENDED_VOCABULARY = ["<pad>", "the", "cat", "dog", "sat", "ran", "and", "a", "bird", "flew", "over", "tree"] as const;

export interface TableSizePreset {
  label: string;
  v: number;
  d: number;
}

/** Illustrative sizes in the range real models use. Computed, never drawn. */
export const TABLE_SIZE_PRESETS: readonly TableSizePreset[] = [
  { label: "This lab's example", v: 7, d: 4 },
  { label: "Small model (illustrative)", v: 32_000, d: 512 },
  { label: "Medium model (illustrative)", v: 50_000, d: 768 },
  { label: "Large model (illustrative)", v: 128_000, d: 4_096 },
];
