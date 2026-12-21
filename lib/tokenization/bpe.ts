import { classifyText, createLookup, lookup, preTokenize } from "./text-processing";
import { formatByte, showWhitespace, utf8BytesOf } from "./unicode";
import type { BpeMergeStep, BpeMode, BpePairCandidate, BpeTrace, Token, Vocabulary, VocabularyEntry } from "./types";

/**
 * Educational Byte Pair Encoding.
 *
 * Training (trainBpe) follows the original algorithm: start from single symbols, count every
 * adjacent pair across the training words, merge the most frequent pair, repeat. Ties are
 * broken alphabetically so the result is deterministic.
 *
 * Encoding (encodeBpe) follows the approach of OpenAI's educational tiktoken implementation:
 * repeatedly merge the adjacent pair with the lowest rank (the earliest-learned merge) until
 * no learned merge applies.
 *
 * Symbols are strings in both modes. In byte mode each byte is stored as the character with
 * the same code (0–255), the same trick GPT-2 uses, so merges are still string concatenation.
 */

export interface BpeMerge {
  left: string;
  right: string;
  result: string;
}

export interface BpeModel {
  mode: BpeMode;
  merges: readonly BpeMerge[];
  /** Pair key → rank (position in `merges`). */
  ranks: Readonly<Record<string, number>>;
  /** Symbol → index of the merge that first created it. */
  createdBy: Readonly<Record<string, number>>;
  vocabulary: Vocabulary;
  unknownToken: string | null;
  trainingWords: number;
}

export const BPE_UNKNOWN = "<unk>";
export const BPE_END_OF_TEXT = "<|endoftext|>";

const pairKey = (left: string, right: string) => JSON.stringify([left, right]);

export function initialSymbols(chunk: string, mode: BpeMode): string[] {
  return mode === "character"
    ? Array.from(chunk)
    : utf8BytesOf(chunk).map((byte) => String.fromCharCode(byte));
}

export function symbolBytes(symbol: string): number[] {
  return Array.from(symbol, (char) => char.charCodeAt(0));
}

const strictDecoder = new TextDecoder("utf-8", { fatal: true });

/** Readable form of a symbol. Byte sequences that are not complete UTF-8 characters show as <E0>. */
export function displaySymbol(symbol: string, mode: BpeMode): string {
  if (mode === "character") return symbol;
  const bytes = symbolBytes(symbol);
  try {
    return strictDecoder.decode(new Uint8Array(bytes));
  } catch {
    return bytes.map((byte) => (byte >= 0x20 && byte < 0x7f ? String.fromCharCode(byte) : `<${formatByte(byte)}>`)).join("");
  }
}

/** True when a byte-mode symbol is not a whole UTF-8 character sequence. */
export function isPartialBytes(symbol: string, mode: BpeMode): boolean {
  if (mode === "character") return false;
  try {
    strictDecoder.decode(new Uint8Array(symbolBytes(symbol)));
    return false;
  } catch {
    return true;
  }
}

function applyMerge(symbols: readonly string[], left: string, right: string): { symbols: string[]; mergedAt: number[] } {
  const result: string[] = [];
  const mergedAt: number[] = [];
  let index = 0;
  while (index < symbols.length) {
    if (symbols[index] === left && symbols[index + 1] === right) {
      result.push(left + right);
      mergedAt.push(result.length - 1);
      index += 2;
    } else {
      result.push(symbols[index] ?? "");
      index += 1;
    }
  }
  return { symbols: result, mergedAt };
}

export interface PairTally {
  left: string;
  right: string;
  count: number;
}

/** Distinct adjacent pairs in first-seen order, each weighted by `weight(sequenceIndex)`. */
function tallyPairs(sequences: readonly (readonly string[])[], weight: (index: number) => number): PairTally[] {
  const positions = createLookup<number>();
  const tallies: PairTally[] = [];
  sequences.forEach((symbols, sequenceIndex) => {
    for (let index = 0; index < symbols.length - 1; index += 1) {
      const left = symbols[index] ?? "";
      const right = symbols[index + 1] ?? "";
      const key = pairKey(left, right);
      const position = lookup(positions, key);
      if (position === undefined) {
        positions[key] = tallies.length;
        tallies.push({ left, right, count: weight(sequenceIndex) });
      } else {
        const tally = tallies[position];
        if (tally) tally.count += weight(sequenceIndex);
      }
    }
  });
  return tallies;
}

/** True when `a` should be merged before `b`: higher count first, ties broken alphabetically. */
function ranksBefore(a: PairTally, b: PairTally): boolean {
  return a.count > b.count || (a.count === b.count && (a.left < b.left || (a.left === b.left && a.right < b.right)));
}

/** The pair training merges next, or null when there are no pairs. */
function bestPair(tallies: readonly PairTally[]): PairTally | null {
  let best: PairTally | null = null;
  for (const tally of tallies) if (best === null || ranksBefore(tally, best)) best = tally;
  return best;
}

export function trainBpe(corpus: string, options: { mode: BpeMode; maxMerges: number }): BpeModel {
  const { mode, maxMerges } = options;

  // Count each distinct pre-tokenized word once, with its frequency.
  const wordCounts = createLookup<number>();
  const words: string[] = [];
  for (const chunk of preTokenize(corpus, "gpt2-regex")) {
    const count = lookup(wordCounts, chunk);
    if (count === undefined) {
      wordCounts[chunk] = 1;
      words.push(chunk);
    } else {
      wordCounts[chunk] = count + 1;
    }
  }
  const frequencies = words.map((word) => lookup(wordCounts, word) ?? 0);
  let sequences = words.map((word) => initialSymbols(word, mode));

  const merges: BpeMerge[] = [];
  while (merges.length < maxMerges) {
    const tallies = tallyPairs(sequences, (index) => frequencies[index] ?? 0);
    const best = bestPair(tallies);
    if (best === null || best.count < 2) break;
    const { left, right } = best;
    merges.push({ left, right, result: left + right });
    sequences = sequences.map((symbols) => applyMerge(symbols, left, right).symbols);
  }

  // Vocabulary: base symbols, then merge results in the order they were learned, then specials.
  const entries: VocabularyEntry[] = [];
  const ids = createLookup<number>();
  const add = (piece: string, kind: VocabularyEntry["kind"], note: string) => {
    if (lookup(ids, piece) !== undefined) return;
    ids[piece] = entries.length;
    entries.push({ id: entries.length, piece, display: displaySymbol(piece, mode), kind, note });
  };

  if (mode === "byte") {
    for (let byte = 0; byte < 256; byte += 1) {
      add(String.fromCharCode(byte), "base", `Byte ${formatByte(byte)}`);
    }
  } else {
    const seen = createLookup<true>();
    const unique: string[] = [];
    for (const char of words.flatMap((word) => Array.from(word))) {
      if (lookup(seen, char) === undefined) {
        seen[char] = true;
        unique.push(char);
      }
    }
    unique.sort((a, b) => (a.codePointAt(0) ?? 0) - (b.codePointAt(0) ?? 0));
    for (const char of unique) add(char, "base", "Character seen in the training text");
  }

  const ranks = createLookup<number>();
  const createdBy = createLookup<number>();
  merges.forEach((merge, rank) => {
    ranks[pairKey(merge.left, merge.right)] = rank;
    if (lookup(createdBy, merge.result) === undefined) createdBy[merge.result] = rank;
    add(
      merge.result,
      "merge",
      `Merge #${rank + 1}: ${showWhitespace(displaySymbol(merge.left, mode))} + ${showWhitespace(displaySymbol(merge.right, mode))}`,
    );
  });

  if (mode === "character") add(BPE_UNKNOWN, "special", "Stands in for characters missing from the base vocabulary");
  add(BPE_END_OF_TEXT, "special", "Marks the end of a document (not added in this lab)");

  return {
    mode,
    merges,
    ranks,
    createdBy,
    vocabulary: { entries, ids },
    unknownToken: mode === "character" ? BPE_UNKNOWN : null,
    trainingWords: frequencies.reduce((sum, count) => sum + count, 0),
  };
}

/** Applies learned merges to each chunk, recording every step for the visualizer. */
export function encodeBpe(chunks: readonly string[], model: BpeModel): BpeTrace {
  const initial = chunks.map((chunk) => initialSymbols(chunk, model.mode));
  const steps: BpeMergeStep[] = [];
  let current: string[][] = initial;

  for (;;) {
    const tallies = tallyPairs(current, () => 1);
    const candidates: BpePairCandidate[] = tallies
      .map((tally) => ({ ...tally, rank: lookup(model.ranks, pairKey(tally.left, tally.right)) ?? null }))
      .filter((candidate) => candidate.rank !== null)
      .sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0));
    const best = candidates[0];
    if (!best || best.rank === null) break;

    const merged = current.map((symbols) => applyMerge(symbols, best.left, best.right));
    steps.push({
      rank: best.rank,
      left: best.left,
      right: best.right,
      result: best.left + best.right,
      occurrences: merged.reduce((sum, chunk) => sum + chunk.mergedAt.length, 0),
      candidates,
      distinctPairs: tallies.length,
      after: merged.map((chunk) => chunk.symbols),
      mergedAt: merged.map((chunk) => chunk.mergedAt),
    });
    current = merged.map((chunk) => chunk.symbols);
  }

  return { kind: "bpe", mode: model.mode, initial, steps };
}

export function finalSymbols(trace: BpeTrace): readonly (readonly string[])[] {
  return trace.steps.at(-1)?.after ?? trace.initial;
}

export function bpeTokens(trace: BpeTrace, model: BpeModel): Token[] {
  const { mode } = model;
  const unknownId = model.unknownToken === null ? undefined : lookup(model.vocabulary.ids, model.unknownToken);
  const tokens: Token[] = [];

  finalSymbols(trace).forEach((symbols, chunkIndex) => {
    const chunk = symbols.join("");
    for (const symbol of symbols) {
      const display = displaySymbol(symbol, mode);
      const id = lookup(model.vocabulary.ids, symbol);

      if (id === undefined) {
        tokens.push({
          text: model.unknownToken ?? "",
          display: model.unknownToken ?? "",
          source: symbol,
          id: unknownId ?? -1,
          kind: "unknown",
          chunkIndex,
          note: `“${symbol}” never appears in the training text, so it is not in the base vocabulary and becomes ${model.unknownToken ?? "unknown"}. Byte-level BPE avoids this: every character is made of bytes, and all 256 bytes are in its vocabulary.`,
        });
        continue;
      }

      const rank = lookup(model.createdBy, symbol);
      const merge = rank === undefined ? undefined : model.merges[rank];
      const note = merge
        ? `Created by merge #${(rank ?? 0) + 1}: ${showWhitespace(displaySymbol(merge.left, mode))} + ${showWhitespace(displaySymbol(merge.right, mode))}.`
        : mode === "byte"
          ? "A base symbol: one of the 256 byte values every byte-level vocabulary starts with."
          : "A base symbol: a single character from the training text. No learned merge applied here.";

      const textClass = classifyText(display);
      let kind: Token["kind"];
      if (isPartialBytes(symbol, mode)) kind = "byte";
      else if (textClass !== "word") kind = textClass;
      else if (!merge || Array.from(display).length === 1) kind = "character";
      else kind = symbol === chunk ? "word" : "subword";

      const token: Token = { text: display, display, source: display, id, kind, chunkIndex, note };
      if (mode === "byte") token.bytes = symbolBytes(symbol);
      tokens.push(token);
    }
  });

  return tokens;
}

export interface BpeTrainingWord {
  word: string;
  count: number;
}

export interface BpeTrainingStep {
  /** The merge learned at this step; null for the starting state. */
  merge: BpeMerge | null;
  /** Every adjacent pair BEFORE this step's merge, weighted by word counts, in merge order (best first). */
  pairs: readonly PairTally[];
  /** Each word's symbols AFTER this step, and the positions that hold the new symbol. */
  words: readonly { symbols: readonly string[]; count: number; mergedAt: readonly number[] }[];
  /** The vocabulary after this step: base characters, then merge results in learned order. */
  vocabulary: readonly string[];
}

/**
 * BPE training on explicit (word, count) pairs, recorded step by step for the lesson figures.
 * Same rule as trainBpe: count adjacent pairs weighted by word frequency, merge the most frequent
 * (ties alphabetical), stop at `maxMerges` or when no pair occurs at least twice. Character mode,
 * no pre-tokenization: each word is taken exactly as given.
 */
export function bpeTrainingSteps(words: readonly BpeTrainingWord[], maxMerges: number): BpeTrainingStep[] {
  if (!Number.isInteger(maxMerges) || maxMerges < 0) throw new RangeError(`maxMerges must be a whole number of at least 0, not ${maxMerges}.`);
  if (words.length === 0 || words.some((w) => w.word.length === 0 || !Number.isInteger(w.count) || w.count < 1)) {
    throw new RangeError("Give at least one non-empty word, each with a whole-number count of at least 1.");
  }
  const counts = words.map((w) => w.count);
  let sequences: string[][] = words.map((w) => Array.from(w.word));
  const base = sequences.flat().filter((c, i, all) => all.indexOf(c) === i).sort((a, b) => (a.codePointAt(0) ?? 0) - (b.codePointAt(0) ?? 0));
  const vocabulary = [...base];
  const sortPairs = (tallies: PairTally[]) => [...tallies].sort((a, b) => (ranksBefore(a, b) ? -1 : ranksBefore(b, a) ? 1 : 0));
  const steps: BpeTrainingStep[] = [];
  let pairs = sortPairs(tallyPairs(sequences, (i) => counts[i] ?? 0));
  steps.push({ merge: null, pairs, words: sequences.map((symbols, i) => ({ symbols, count: counts[i] ?? 0, mergedAt: [] })), vocabulary: [...vocabulary] });
  while (steps.length - 1 < maxMerges) {
    const best = pairs[0];
    if (!best || best.count < 2) break;
    const merge: BpeMerge = { left: best.left, right: best.right, result: best.left + best.right };
    const merged = sequences.map((symbols) => applyMerge(symbols, merge.left, merge.right));
    sequences = merged.map((m) => m.symbols);
    if (!vocabulary.includes(merge.result)) vocabulary.push(merge.result);
    steps.push({ merge, pairs, words: merged.map((m, i) => ({ symbols: m.symbols, count: counts[i] ?? 0, mergedAt: m.mergedAt })), vocabulary: [...vocabulary] });
    pairs = sortPairs(tallyPairs(sequences, (i) => counts[i] ?? 0));
  }
  return steps;
}
