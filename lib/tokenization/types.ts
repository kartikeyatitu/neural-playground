/**
 * Shared types for the educational tokenizers. Everything in lib/tokenization is plain
 * TypeScript with no React or Next.js imports, so it can be unit-tested directly and reused
 * by any page.
 */

export type AlgorithmId = "bpe" | "wordpiece" | "unigram" | "word" | "character";

/** BPE can start from Unicode characters or from UTF-8 bytes ("byte-level BPE"). */
export type BpeMode = "character" | "byte";

export type NormalizationId = "none" | "lowercase" | "nfkc-collapse";
export type PreTokenizationId = "gpt2-regex" | "whitespace-punctuation" | "metaspace" | "none";

export type TokenKind =
  | "word"
  | "subword"
  | "continuation"
  | "character"
  | "byte"
  | "punctuation"
  | "number"
  | "whitespace"
  | "unknown";

export interface Token {
  /** The vocabulary entry, exactly as stored (e.g. "##ization", "▁trans", "<unk>"). */
  text: string;
  /** Human-readable form; byte tokens that are not complete characters are shown as hex. */
  display: string;
  /** The text this token stands for after normalization (for an unknown token, the text it replaced). */
  source: string;
  id: number;
  kind: TokenKind;
  /** Index of the pre-tokenized chunk this token came from. */
  chunkIndex: number;
  /** How this token relates to the vocabulary, written for the token inspector. */
  note: string;
  /** The token's bytes, when they differ from the UTF-8 encoding of `source` (byte-level BPE). */
  bytes?: readonly number[];
}

export type VocabularyEntryKind = "special" | "base" | "merge" | "word" | "subword" | "continuation" | "character";

export interface VocabularyEntry {
  id: number;
  piece: string;
  display: string;
  kind: VocabularyEntryKind;
  /** Unigram only: the piece's log probability. */
  score?: number;
  note?: string;
}

export interface Vocabulary {
  entries: readonly VocabularyEntry[];
  /** piece → id. A null-prototype object, so keys such as "constructor" are safe. */
  ids: Readonly<Record<string, number>>;
}

export interface TokenizerConfig {
  id: string;
  algorithm: AlgorithmId;
  label: string;
  normalization: NormalizationId;
  preTokenization: PreTokenizationId;
  unknownToken: string | null;
}

// ── Algorithm traces: the intermediate data each visualizer draws ────────────────────

export interface BpePairCandidate {
  left: string;
  right: string;
  /** Position in the learned merge list (lower merges first), or null if no rule exists. */
  rank: number | null;
  /** How often the pair appears side by side in the current sequence. */
  count: number;
}

export interface BpeMergeStep {
  rank: number;
  left: string;
  right: string;
  result: string;
  /** How many times the pair was merged in this step. */
  occurrences: number;
  /** Mergeable pairs present before this step, best rank first. */
  candidates: readonly BpePairCandidate[];
  /** Distinct adjacent pairs before this step, including ones with no merge rule. */
  distinctPairs: number;
  /** Symbols per chunk after the merge. */
  after: readonly (readonly string[])[];
  /** Per chunk, the indices in `after` that hold a newly merged symbol. */
  mergedAt: readonly (readonly number[])[];
}

export interface BpeTrace {
  kind: "bpe";
  mode: BpeMode;
  initial: readonly (readonly string[])[];
  steps: readonly BpeMergeStep[];
}

export interface WordPieceAttempt {
  start: number;
  end: number;
  candidate: string;
  found: boolean;
}

export interface WordPieceSegmentation {
  word: string;
  characters: readonly string[];
  attempts: readonly WordPieceAttempt[];
  pieces: readonly string[];
  /** Character position where no piece matched; the whole word became the unknown token. */
  failedAt: number | null;
  /** True when the word was longer than the maximum and skipped. */
  tooLong: boolean;
}

export interface WordPieceTrace {
  kind: "wordpiece";
  words: readonly WordPieceSegmentation[];
}

export interface LatticeEdge {
  start: number;
  end: number;
  piece: string;
  score: number;
  unknown: boolean;
}

export interface UnigramPath {
  pieces: readonly LatticeEdge[];
  score: number;
}

export interface UnigramLattice {
  chunk: string;
  characters: readonly string[];
  edges: readonly LatticeEdge[];
  /** Best paths by total log probability, best first. paths[0] is the Viterbi path. */
  paths: readonly UnigramPath[];
  /** Greedy longest-match over the same vocabulary, for comparison. */
  greedy: UnigramPath;
}

export interface UnigramTrace {
  kind: "unigram";
  lattices: readonly UnigramLattice[];
}

export interface WordLookup {
  word: string;
  id: number | null;
}

export interface WordTrace {
  kind: "word";
  lookups: readonly WordLookup[];
}

export interface CharacterTrace {
  kind: "character";
}

export type AlgorithmTrace = BpeTrace | WordPieceTrace | UnigramTrace | WordTrace | CharacterTrace;

export interface TokenizationResult {
  config: TokenizerConfig;
  input: string;
  normalized: string;
  preTokens: readonly string[];
  tokens: readonly Token[];
  unknownCount: number;
  vocabulary: Vocabulary;
  trace: AlgorithmTrace;
}
