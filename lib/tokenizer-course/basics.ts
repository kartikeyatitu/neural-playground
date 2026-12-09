/**
 * Implementation Lab, lessons 1–5: tokenizer interface, vocabulary, encoding and decoding,
 * character-level and word-level tokenizers.
 *
 * Code between `// #region <name>` and `// #endregion` is shown on the Implement page.
 * After editing a region, run `npm run snippets` to refresh the displayed copy.
 */

// #region tokenizer-interface
/** Every tokenizer in this course turns text into token IDs and back. */
export interface Tokenizer {
  encode(text: string): number[];
  decode(ids: readonly number[]): string;
}
// #endregion

// #region whitespace-split
/** The simplest splitter: break text at runs of whitespace and drop the whitespace. */
export function whitespaceSplit(text: string): string[] {
  return text.split(/\s+/).filter((piece) => piece.length > 0);
}
// #endregion

// #region vocabulary
export interface Vocabulary {
  /** token → ID. A prototype-free object, so tokens such as "constructor" are safe keys. */
  readonly tokenToId: Readonly<Record<string, number>>;
  /** ID → token: the array index is the ID. */
  readonly idToToken: readonly string[];
}

/** Assigns IDs 0, 1, 2, … in order of first appearance; duplicates keep their first ID. */
export function buildVocabulary(tokens: readonly string[]): Vocabulary {
  const tokenToId: Record<string, number> = Object.create(null);
  const idToToken: string[] = [];
  for (const token of tokens) {
    if (Object.hasOwn(tokenToId, token)) continue;
    tokenToId[token] = idToToken.length;
    idToToken.push(token);
  }
  return { tokenToId, idToToken };
}

export function lookupId(vocabulary: Vocabulary, token: string): number | undefined {
  return Object.hasOwn(vocabulary.tokenToId, token) ? vocabulary.tokenToId[token] : undefined;
}
// #endregion

// #region encode-decode
/** Tokens → IDs. Tokens missing from the vocabulary become the unknown token's ID. */
export function encodeTokens(tokens: readonly string[], vocabulary: Vocabulary, unknownToken: string): number[] {
  const unknownId = lookupId(vocabulary, unknownToken);
  if (unknownId === undefined) {
    throw new Error(`The unknown token ${unknownToken} must be in the vocabulary`);
  }
  return tokens.map((token) => lookupId(vocabulary, token) ?? unknownId);
}

/** IDs → text: look up each ID and join the tokens with `separator`. */
export function decodeIds(ids: readonly number[], vocabulary: Vocabulary, separator = ""): string {
  return ids
    .map((id) => {
      const token = vocabulary.idToToken[id];
      if (token === undefined) throw new RangeError(`ID ${id} is not in the vocabulary`);
      return token;
    })
    .join(separator);
}
// #endregion

// #region character-tokenizer
export const CHARACTER_UNKNOWN = "[UNK]";

export interface TrainedTokenizer extends Tokenizer {
  vocabulary: Vocabulary;
}

/** One token per Unicode code point. The vocabulary is every character seen in the corpus. */
export function trainCharacterTokenizer(corpus: string): TrainedTokenizer {
  // Array.from splits by code point; corpus.split("") would break emoji into UTF-16 halves.
  const vocabulary = buildVocabulary([CHARACTER_UNKNOWN, ...Array.from(corpus)]);
  return {
    vocabulary,
    encode: (text) => encodeTokens(Array.from(text), vocabulary, CHARACTER_UNKNOWN),
    decode: (ids) => decodeIds(ids, vocabulary),
  };
}
// #endregion

// #region word-tokenizer
export const WORD_UNKNOWN = "[UNK]";

// A run of letters, marks or digits, or a single punctuation/symbol character.
const WORD_PATTERN = new RegExp("[\\p{L}\\p{M}\\p{N}]+|[^\\p{L}\\p{M}\\p{N}\\s]", "gu");

export function splitWords(text: string): string[] {
  return text.toLowerCase().match(WORD_PATTERN) ?? [];
}

/** Keeps every word seen at least `minCount` times; everything else becomes [UNK]. */
export function trainWordTokenizer(corpus: string, minCount = 1): TrainedTokenizer {
  const counts: Record<string, number> = Object.create(null);
  const firstSeen: string[] = [];
  for (const word of splitWords(corpus)) {
    if (!Object.hasOwn(counts, word)) firstSeen.push(word);
    counts[word] = (counts[word] ?? 0) + 1;
  }
  const kept = firstSeen.filter((word) => (counts[word] ?? 0) >= minCount);
  const vocabulary = buildVocabulary([WORD_UNKNOWN, ...kept]);
  return {
    vocabulary,
    encode: (text) => encodeTokens(splitWords(text), vocabulary, WORD_UNKNOWN),
    // Lossy: case, original spacing and unknown words cannot be restored.
    decode: (ids) => decodeIds(ids, vocabulary, " "),
  };
}
// #endregion

// #region exercise-count-unknown
/** Exercise solution: how many IDs in an encoded sequence are the unknown token? */
export function countUnknown(ids: readonly number[], vocabulary: Vocabulary, unknownToken: string): number {
  const unknownId = lookupId(vocabulary, unknownToken);
  return ids.filter((id) => id === unknownId).length;
}
// #endregion

// #region exercise-split-keeping-whitespace
/** Exercise solution: keep whitespace runs as their own pieces, so joining is lossless. */
export function splitKeepingWhitespace(text: string): string[] {
  return text.match(/\s+|\S+/g) ?? [];
}
// #endregion

// #region exercise-extend-vocabulary
/** Exercise solution: add tokens without changing any existing ID. */
export function extendVocabulary(vocabulary: Vocabulary, tokens: readonly string[]): Vocabulary {
  return buildVocabulary([...vocabulary.idToToken, ...tokens]);
}
// #endregion

// #region exercise-decode-skipping-unknown
/** Exercise solution: decode, but leave unknown tokens out instead of printing [UNK]. */
export function decodeSkippingUnknown(
  ids: readonly number[],
  vocabulary: Vocabulary,
  unknownToken: string,
  separator = "",
): string {
  const unknownId = lookupId(vocabulary, unknownToken);
  return decodeIds(ids.filter((id) => id !== unknownId), vocabulary, separator);
}
// #endregion

// #region exercise-character-frequencies
/** Exercise solution: how often each code point appears, most frequent first. */
export function characterFrequencies(corpus: string): [string, number][] {
  const counts: Record<string, number> = Object.create(null);
  const order: string[] = [];
  for (const char of Array.from(corpus)) {
    if (!Object.hasOwn(counts, char)) order.push(char);
    counts[char] = (counts[char] ?? 0) + 1;
  }
  return order
    .map((char): [string, number] => [char, counts[char] ?? 0])
    .sort((a, b) => b[1] - a[1]);
}
// #endregion
