/**
 * Implementation Lab, lessons 6–8: BPE training, BPE encoding and byte-level BPE.
 * Regions between `// #region` and `// #endregion` are shown on the Implement page.
 */
import { buildVocabulary, lookupId, type Tokenizer, type Vocabulary } from "./basics";

// #region bpe-types
export interface Merge {
  left: string;
  right: string;
}

/** A merge plus how often its pair occurred when it was learned. */
export interface LearnedMerge extends Merge {
  count: number;
}

/** One distinct training word, split into its current symbols, with its frequency. */
interface WordEntry {
  symbols: string[];
  count: number;
}

const pairKey = (left: string, right: string) => JSON.stringify([left, right]);
// #endregion

// #region count-pairs
/** Counts every adjacent symbol pair, weighted by word frequency, in first-seen order. */
function countPairs(words: readonly WordEntry[]): LearnedMerge[] {
  const position: Record<string, number> = Object.create(null);
  const pairs: LearnedMerge[] = [];
  for (const { symbols, count } of words) {
    for (let i = 0; i + 1 < symbols.length; i += 1) {
      const left = symbols[i] ?? "";
      const right = symbols[i + 1] ?? "";
      const key = pairKey(left, right);
      const index = position[key];
      if (index === undefined) {
        position[key] = pairs.length;
        pairs.push({ left, right, count });
      } else {
        const pair = pairs[index];
        if (pair) pair.count += count;
      }
    }
  }
  return pairs;
}
// #endregion

// #region merge-pair
/** Replaces every non-overlapping occurrence of (left, right), scanning left to right. */
export function mergePair(symbols: readonly string[], merge: Merge): string[] {
  const merged: string[] = [];
  let i = 0;
  while (i < symbols.length) {
    if (symbols[i] === merge.left && symbols[i + 1] === merge.right) {
      merged.push(merge.left + merge.right);
      i += 2;
    } else {
      merged.push(symbols[i] ?? "");
      i += 1;
    }
  }
  return merged;
}
// #endregion

// #region train-bpe
/**
 * Learns up to `numMerges` merges from word frequencies, e.g. { hug: 10, pug: 5 }.
 * Each round merges the most frequent pair; ties go to the pair seen first.
 */
export function trainBpe(wordCounts: Readonly<Record<string, number>>, numMerges: number): LearnedMerge[] {
  let words: WordEntry[] = Object.keys(wordCounts).map((word) => ({
    symbols: Array.from(word),
    count: wordCounts[word] ?? 0,
  }));
  const merges: LearnedMerge[] = [];

  while (merges.length < numMerges) {
    let best: LearnedMerge | undefined;
    for (const pair of countPairs(words)) {
      if (!best || pair.count > best.count) best = pair;
    }
    if (!best || best.count < 2) break; // nothing worth merging
    const merge = { left: best.left, right: best.right };
    merges.push({ ...merge, count: best.count });
    words = words.map(({ symbols, count }) => ({ symbols: mergePair(symbols, merge), count }));
  }
  return merges;
}
// #endregion

// #region encode-word
/** Merge rank: the position of each merge in the learned list. Build once, reuse for every word. */
export function buildRanks(merges: readonly Merge[]): Readonly<Record<string, number>> {
  const ranks: Record<string, number> = Object.create(null);
  merges.forEach((merge, rank) => {
    const key = pairKey(merge.left, merge.right);
    if (!Object.hasOwn(ranks, key)) ranks[key] = rank;
  });
  return ranks;
}

/**
 * Splits a word into characters, then repeatedly applies the earliest-learned merge
 * (lowest rank) present in the word, until no learned merge applies.
 * If `trace` is given, the symbols after each merge are appended to it.
 */
export function encodeWord(word: string, ranks: Readonly<Record<string, number>>, trace?: string[][]): string[] {
  let symbols = Array.from(word);
  for (;;) {
    let best: { merge: Merge; rank: number } | undefined;
    for (let i = 0; i + 1 < symbols.length; i += 1) {
      const merge = { left: symbols[i] ?? "", right: symbols[i + 1] ?? "" };
      const rank = ranks[pairKey(merge.left, merge.right)];
      if (rank !== undefined && (!best || rank < best.rank)) best = { merge, rank };
    }
    if (!best) return symbols;
    symbols = mergePair(symbols, best.merge);
    trace?.push(symbols);
  }
}
// #endregion

// #region byte-symbols
const encoder = new TextEncoder();
const decoder = new TextDecoder(); // invalid byte sequences decode to U+FFFD

/** One symbol per UTF-8 byte: byte b becomes String.fromCharCode(b). */
export function textToByteSymbols(text: string): string[] {
  return Array.from(encoder.encode(text), (byte) => String.fromCharCode(byte));
}

export function byteSymbolsToText(symbols: readonly string[]): string {
  return decoder.decode(Uint8Array.from(Array.from(symbols.join(""), (char) => char.charCodeAt(0))));
}

/** Readable form of a byte symbol, e.g. "c3a9" for the two bytes of "é". */
export function byteHex(symbol: string): string {
  return Array.from(symbol, (char) => char.charCodeAt(0).toString(16).padStart(2, "0")).join(" ");
}
// #endregion

// #region byte-level-tokenizer
export interface ByteLevelTokenizer extends Tokenizer {
  vocabulary: Vocabulary;
  merges: readonly LearnedMerge[];
  /** Byte-symbol tokens for `text`, before the ID lookup. */
  tokenize(text: string): string[];
}

// Keep a leading space with the following word, as GPT-2 does; runs of spaces stay together.
const CHUNK_PATTERN = / ?[^ ]+| +/g;

export function trainByteLevelTokenizer(corpus: string, numMerges: number): ByteLevelTokenizer {
  // Train BPE on byte strings: each "character" of a training word is one byte.
  const wordCounts: Record<string, number> = Object.create(null);
  for (const chunk of corpus.match(CHUNK_PATTERN) ?? []) {
    const bytes = textToByteSymbols(chunk).join("");
    wordCounts[bytes] = (wordCounts[bytes] ?? 0) + 1;
  }
  const merges = trainBpe(wordCounts, numMerges);
  const ranks = buildRanks(merges);

  // All 256 single bytes come first, so every possible input can be encoded: no [UNK].
  const byteValues = Array.from({ length: 256 }, (_, byte) => String.fromCharCode(byte));
  const vocabulary = buildVocabulary([...byteValues, ...merges.map((merge) => merge.left + merge.right)]);

  const tokenize = (text: string) =>
    (text.match(CHUNK_PATTERN) ?? []).flatMap((chunk) => encodeWord(textToByteSymbols(chunk).join(""), ranks));

  return {
    vocabulary,
    merges,
    tokenize,
    encode: (text) => tokenize(text).map((token) => lookupId(vocabulary, token) ?? -1),
    decode: (ids) => byteSymbolsToText(ids.map((id) => vocabulary.idToToken[id] ?? "")),
  };
}
// #endregion

// #region exercise-apply-merges-in-order
/** Exercise solution: the naive encoder that applies every merge once, in learned order. */
export function applyMergesInOrder(word: string, merges: readonly Merge[]): string[] {
  let symbols = Array.from(word);
  for (const merge of merges) symbols = mergePair(symbols, merge);
  return symbols;
}
// #endregion

// #region exercise-vocabulary-after-training
/** Exercise solution: the BPE vocabulary is the base characters plus one entry per merge. */
export function vocabularyAfterTraining(wordCounts: Readonly<Record<string, number>>, numMerges: number): string[] {
  const base = Array.from(Object.keys(wordCounts).join(""));
  const characters = base.filter((char, index) => base.indexOf(char) === index).sort();
  return [...characters, ...trainBpe(wordCounts, numMerges).map((merge) => merge.left + merge.right)];
}
// #endregion

// #region exercise-bytes-per-character
/** Exercise solution: each code point with its UTF-8 length (1 to 4 bytes). */
export function bytesPerCharacter(text: string): [string, number][] {
  return Array.from(text, (char): [string, number] => [char, encoder.encode(char).length]);
}
// #endregion
