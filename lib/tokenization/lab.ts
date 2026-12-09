import {
  BPE_MAX_MERGES,
  BPE_TRAINING_TEXT,
  CHARACTER_UNKNOWN,
  CHARACTER_VOCABULARY,
  UNIGRAM_PIECES,
  UNIGRAM_SPECIAL_TOKENS,
  UNIGRAM_UNKNOWN,
  WORD_UNKNOWN,
  WORD_VOCABULARY,
  WORDPIECE_UNKNOWN,
  WORDPIECE_VOCABULARY,
} from "../../content/experiments/tokenization/vocabularies";
import { bpeTokens, encodeBpe, trainBpe, type BpeModel } from "./bpe";
import { classifyText, createLookup, lookup, normalize, preTokenize } from "./text-processing";
import { formatCodePoint, utf8BytesOf } from "./unicode";
import { fuseUnknown, unigramLattice, type UnigramModel } from "./unigram";
import { CONTINUATION_PREFIX, segmentWordPiece } from "./wordpiece";
import type {
  AlgorithmId,
  BpeMode,
  Token,
  TokenizationResult,
  TokenizerConfig,
  Vocabulary,
  VocabularyEntry,
} from "./types";

/**
 * The lab's educational tokenizers: each algorithm paired with its normalization,
 * pre-tokenization and small vocabulary. All computation runs on the learner's input.
 */

export const TOKENIZER_CONFIGS: Readonly<Record<`${AlgorithmId}` | "bpe-byte", TokenizerConfig>> = {
  bpe: {
    id: "bpe",
    algorithm: "bpe",
    label: "BPE (characters)",
    normalization: "none",
    preTokenization: "gpt2-regex",
    unknownToken: "<unk>",
  },
  "bpe-byte": {
    id: "bpe-byte",
    algorithm: "bpe",
    label: "BPE (byte-level)",
    normalization: "none",
    preTokenization: "gpt2-regex",
    unknownToken: null,
  },
  wordpiece: {
    id: "wordpiece",
    algorithm: "wordpiece",
    label: "WordPiece",
    normalization: "lowercase",
    preTokenization: "whitespace-punctuation",
    unknownToken: WORDPIECE_UNKNOWN,
  },
  unigram: {
    id: "unigram",
    algorithm: "unigram",
    label: "Unigram",
    normalization: "nfkc-collapse",
    preTokenization: "metaspace",
    unknownToken: UNIGRAM_UNKNOWN,
  },
  word: {
    id: "word",
    algorithm: "word",
    label: "Word-level",
    normalization: "lowercase",
    preTokenization: "whitespace-punctuation",
    unknownToken: WORD_UNKNOWN,
  },
  character: {
    id: "character",
    algorithm: "character",
    label: "Character-level",
    normalization: "none",
    preTokenization: "none",
    unknownToken: CHARACTER_UNKNOWN,
  },
};

export function configFor(algorithm: AlgorithmId, bpeMode: BpeMode): TokenizerConfig {
  return algorithm === "bpe" && bpeMode === "byte" ? TOKENIZER_CONFIGS["bpe-byte"] : TOKENIZER_CONFIGS[algorithm];
}

// ── Vocabularies (built once, on first use) ─────────────────────────────────────────

function listVocabulary(pieces: readonly string[], classify: (piece: string) => VocabularyEntry["kind"]): Vocabulary {
  const ids = createLookup<number>();
  const entries: VocabularyEntry[] = [];
  for (const piece of pieces) {
    if (lookup(ids, piece) !== undefined) continue;
    ids[piece] = entries.length;
    entries.push({ id: entries.length, piece, display: piece, kind: classify(piece) });
  }
  return { entries, ids };
}

const isSpecial = (piece: string) => /^(\[[A-Z]+\]|<\/?[a-z]+>)$/.test(piece);

interface Models {
  bpe: Partial<Record<BpeMode, BpeModel>>;
  wordpiece?: Vocabulary;
  word?: Vocabulary;
  character?: Vocabulary;
  unigram?: { vocabulary: Vocabulary; model: UnigramModel };
}

const models: Models = { bpe: {} };

export function bpeModel(mode: BpeMode): BpeModel {
  const cached = models.bpe[mode];
  if (cached) return cached;
  const model = trainBpe(BPE_TRAINING_TEXT, { mode, maxMerges: BPE_MAX_MERGES });
  models.bpe[mode] = model;
  return model;
}

function wordPieceVocabulary(): Vocabulary {
  models.wordpiece ??= listVocabulary(WORDPIECE_VOCABULARY, (piece) =>
    isSpecial(piece) ? "special" : piece.startsWith(CONTINUATION_PREFIX) ? "continuation" : Array.from(piece).length === 1 ? "character" : "subword",
  );
  return models.wordpiece;
}

function wordVocabulary(): Vocabulary {
  models.word ??= listVocabulary(WORD_VOCABULARY, (piece) => (isSpecial(piece) ? "special" : "word"));
  return models.word;
}

function characterVocabulary(): Vocabulary {
  models.character ??= listVocabulary(CHARACTER_VOCABULARY, (piece) => (isSpecial(piece) ? "special" : "character"));
  return models.character;
}

function unigram(): { vocabulary: Vocabulary; model: UnigramModel } {
  if (models.unigram) return models.unigram;
  const scores = createLookup<number>();
  const ids = createLookup<number>();
  const entries: VocabularyEntry[] = [];
  for (const special of UNIGRAM_SPECIAL_TOKENS) {
    ids[special] = entries.length;
    entries.push({ id: entries.length, piece: special, display: special, kind: "special" });
  }
  let lowest = 0;
  let longest = 1;
  for (const [piece, score] of UNIGRAM_PIECES) {
    if (lookup(ids, piece) !== undefined) continue;
    scores[piece] = score;
    ids[piece] = entries.length;
    entries.push({
      id: entries.length,
      piece,
      display: piece,
      kind: Array.from(piece).length === 1 ? "character" : "subword",
      score,
    });
    lowest = Math.min(lowest, score);
    longest = Math.max(longest, Array.from(piece).length);
  }
  models.unigram = {
    vocabulary: { entries, ids },
    model: { scores, unknownToken: UNIGRAM_UNKNOWN, unknownScore: lowest - 10, maxPieceLength: longest },
  };
  return models.unigram;
}

export function vocabularyFor(algorithm: AlgorithmId, bpeMode: BpeMode): Vocabulary {
  switch (algorithm) {
    case "bpe":
      return bpeModel(bpeMode).vocabulary;
    case "wordpiece":
      return wordPieceVocabulary();
    case "unigram":
      return unigram().vocabulary;
    case "word":
      return wordVocabulary();
    case "character":
      return characterVocabulary();
  }
}

// ── Running a tokenizer ─────────────────────────────────────────────────────────────

function kindFromText(text: string, wholeChunk: boolean): Token["kind"] {
  const textClass = classifyText(text);
  if (textClass !== "word") return textClass;
  return wholeChunk ? "word" : "subword";
}

const LEADING_WORD = new RegExp("^▁?[\\p{L}\\p{M}\\p{N}]*", "u");

/** "▁tokens," → "▁tokens": the word part of a metaspace chunk, without trailing punctuation. */
function leadingWord(chunk: string): string {
  return chunk.match(LEADING_WORD)?.[0] ?? chunk;
}

export function tokenize(text: string, algorithm: AlgorithmId, bpeMode: BpeMode = "character"): TokenizationResult {
  const config = configFor(algorithm, bpeMode);
  const normalized = normalize(text, config.normalization);
  const preTokens = preTokenize(normalized, config.preTokenization);
  const vocabulary = vocabularyFor(algorithm, bpeMode);
  const idOf = (piece: string) => lookup(vocabulary.ids, piece);
  const unknownId = config.unknownToken === null ? -1 : (idOf(config.unknownToken) ?? -1);

  const finish = (tokens: Token[], trace: TokenizationResult["trace"]): TokenizationResult => ({
    config,
    input: text,
    normalized,
    preTokens,
    tokens,
    unknownCount: tokens.filter((token) => token.kind === "unknown").length,
    vocabulary,
    trace,
  });

  switch (algorithm) {
    case "bpe": {
      const model = bpeModel(bpeMode);
      const trace = encodeBpe(preTokens, model);
      return finish(bpeTokens(trace, model), trace);
    }

    case "wordpiece": {
      const words = preTokens.map((chunk) => segmentWordPiece(chunk, vocabulary));
      const tokens: Token[] = words.flatMap((segmentation, chunkIndex): Token[] => {
        if (segmentation.failedAt !== null) {
          const note = segmentation.tooLong
            ? `“${segmentation.word}” is longer than 100 characters, so it becomes ${WORDPIECE_UNKNOWN} without being split.`
            : `No vocabulary piece starts with “${segmentation.characters[segmentation.failedAt] ?? ""}”, so the whole word “${segmentation.word}” becomes ${WORDPIECE_UNKNOWN}. Pieces already found are discarded.`;
          return [
            { text: WORDPIECE_UNKNOWN, display: WORDPIECE_UNKNOWN, source: segmentation.word, id: unknownId, kind: "unknown", chunkIndex, note },
          ];
        }
        return segmentation.pieces.map((piece) => {
          const continuation = piece.startsWith(CONTINUATION_PREFIX);
          const bare = continuation ? piece.slice(CONTINUATION_PREFIX.length) : piece;
          const kind: Token["kind"] = continuation
            ? "continuation"
            : segmentation.pieces.length === 1
              ? kindFromText(piece, true)
              : "subword";
          const note = continuation
            ? `Continuation piece: “##” means it joins the previous piece with no space. It was the longest match for the rest of “${segmentation.word}”.`
            : segmentation.pieces.length === 1
              ? `The whole word “${piece}” is in the vocabulary, so it stays one token.`
              : `Word-initial piece: the longest vocabulary entry matching the start of “${segmentation.word}”.`;
          return { text: piece, display: piece, source: bare, id: idOf(piece) ?? unknownId, kind, chunkIndex, note };
        });
      });
      return finish(tokens, { kind: "wordpiece", words });
    }

    case "unigram": {
      const { model } = unigram();
      const lattices = preTokens.map((chunk) => unigramLattice(chunk, model));
      const tokens: Token[] = lattices.flatMap((lattice, chunkIndex): Token[] => {
        const best = lattice.paths[0];
        if (!best) return [];
        return fuseUnknown(best.pieces).map((edge) => {
          if (edge.unknown) {
            return {
              text: UNIGRAM_UNKNOWN,
              display: UNIGRAM_UNKNOWN,
              source: edge.piece,
              id: unknownId,
              kind: "unknown",
              chunkIndex,
              note: `“${edge.piece}” has no vocabulary piece, so it becomes ${UNIGRAM_UNKNOWN} (penalty score ${model.unknownScore}). Consecutive unknown characters are joined into one ${UNIGRAM_UNKNOWN}, as SentencePiece does.`,
            };
          }
          const kind = edge.piece === "▁" ? "whitespace" : kindFromText(edge.piece, edge.piece === leadingWord(lattice.chunk));
          return {
            text: edge.piece,
            display: edge.piece,
            source: edge.piece.replace(/▁/g, " "),
            id: idOf(edge.piece) ?? unknownId,
            kind,
            chunkIndex,
            note: `Log probability ${edge.score}. It is on the highest-scoring path for “${lattice.chunk}” (total ${best.score}).`,
          };
        });
      });
      return finish(tokens, { kind: "unigram", lattices });
    }

    case "word": {
      const lookups = preTokens.map((word) => ({ word, id: idOf(word) ?? null }));
      const tokens: Token[] = lookups.map(({ word, id }, chunkIndex) =>
        id === null
          ? {
              text: WORD_UNKNOWN,
              display: WORD_UNKNOWN,
              source: word,
              id: unknownId,
              kind: "unknown",
              chunkIndex,
              note: `“${word}” is not in the vocabulary, so it becomes ${WORD_UNKNOWN} and its meaning is lost.`,
            }
          : {
              text: word,
              display: word,
              source: word,
              id,
              kind: kindFromText(word, true),
              chunkIndex,
              note: `Exact match for the whole word “${word}” in the vocabulary.`,
            },
      );
      return finish(tokens, { kind: "word", lookups });
    }

    case "character": {
      const tokens: Token[] = Array.from(normalized, (char) => {
        const id = idOf(char);
        const detail = `${formatCodePoint(char)}, ${utf8BytesOf(char).length} UTF-8 byte${utf8BytesOf(char).length === 1 ? "" : "s"}`;
        return id === undefined
          ? {
              text: CHARACTER_UNKNOWN,
              display: CHARACTER_UNKNOWN,
              source: char,
              id: unknownId,
              kind: "unknown" as const,
              chunkIndex: 0,
              note: `“${char}” (${detail}) is outside this vocabulary (ASCII and Devanagari), so it becomes ${CHARACTER_UNKNOWN}.`,
            }
          : {
              text: char,
              display: char,
              source: char,
              id,
              kind: classifyText(char) === "word" ? ("character" as const) : classifyText(char),
              chunkIndex: 0,
              note: `One character, one token: ${detail}.`,
            };
      });
      return finish(tokens, { kind: "character" });
    }
  }
}

export interface ComparisonRow {
  config: TokenizerConfig;
  tokens: number;
  unknown: number;
  vocabularySize: number;
  /** The tokens themselves, as displayed, for the side-by-side view. */
  pieces: string[];
}

/** Runs every educational configuration on the same text, for the efficiency comparison. */
export function compareTokenizers(text: string): ComparisonRow[] {
  const runs: [AlgorithmId, BpeMode][] = [
    ["character", "character"],
    ["word", "character"],
    ["bpe", "character"],
    ["bpe", "byte"],
    ["wordpiece", "character"],
    ["unigram", "character"],
  ];
  return runs.map(([algorithm, mode]) => {
    const result = tokenize(text, algorithm, mode);
    return {
      config: result.config,
      tokens: result.tokens.length,
      unknown: result.unknownCount,
      vocabularySize: result.vocabulary.entries.length,
      pieces: result.tokens.map((token) => token.display),
    };
  });
}
