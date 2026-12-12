/**
 * Embedding lookup for the Experiment: a tiny lowercasing tokenizer over a fixed toy
 * vocabulary, then row selection from the embedding table.
 *
 * The tokenizer is intentionally simple: lowercase, then split into runs of letters/digits
 * and single punctuation marks. Lowercasing is a choice this toy makes so “The” and “the”
 * share one ID; many real tokenizers are case-sensitive and give them different IDs.
 */
import { lookupRows, oneHot, vectorTimesMatrix, type Matrix, type Vector } from "./vector-math";

/** Longest text the lab accepts, in UTF-16 code units. */
export const MAX_LOOKUP_INPUT = 120;
/** Most tokens the lab looks up; later tokens are dropped and reported as truncated. */
export const MAX_LOOKUP_TOKENS = 12;

export interface ToyToken {
  /** The token as looked up (already lowercased). */
  text: string;
  /** Its row index in the embedding table, or null when the vocabulary has no such token. */
  id: number | null;
}

export interface ToyTokenization {
  tokens: ToyToken[];
  /** True when the text had more than MAX_LOOKUP_TOKENS tokens. */
  truncated: boolean;
}

export interface LookupStep {
  position: number;
  text: string;
  id: number | null;
  /** The selected row, or null for a token with no row. */
  vector: Vector | null;
}

// Built with the constructor: the compile target predates \p{…} in regex literals.
const WORD_OR_SYMBOL = new RegExp("[\\p{L}\\p{N}]+|[^\\s\\p{L}\\p{N}]", "gu");

/** Lowercase, split, and map each piece to its ID in `vocabulary` (null if absent). */
export function tokenizeToy(text: string, vocabulary: readonly string[]): ToyTokenization {
  const pieces = text.slice(0, MAX_LOOKUP_INPUT).toLowerCase().match(WORD_OR_SYMBOL) ?? [];
  const tokens = pieces.slice(0, MAX_LOOKUP_TOKENS).map((piece) => {
    const index = vocabulary.indexOf(piece);
    return { text: piece, id: index === -1 ? null : index };
  });
  return { tokens, truncated: pieces.length > MAX_LOOKUP_TOKENS };
}

/** Look up every token in order. Tokens without an ID keep their position but get no vector. */
export function lookupSequence(table: Matrix, tokens: readonly ToyToken[]): LookupStep[] {
  return tokens.map((token, position) => ({
    position,
    text: token.text,
    id: token.id,
    vector: token.id === null ? null : (lookupRows(table, [token.id])[0] ?? null),
  }));
}

/** Positions in the sequence that read the given row. */
export function positionsUsingRow(steps: readonly LookupStep[], id: number): number[] {
  return steps.filter((step) => step.id === id).map((step) => step.position);
}

/** onehot(id) · E: the matrix-product view of a lookup. Equal to row `id` of the table. */
export function oneHotLookup(table: Matrix, id: number): { oneHot: number[]; product: number[] } {
  const vector = oneHot(id, table.length);
  return { oneHot: vector, product: vectorTimesMatrix(vector, table) };
}
