/**
 * Small, hand-written vocabularies and training text for the lab's educational tokenizers.
 *
 * Production tokenizers learn vocabularies of 30,000 to 200,000+ entries from huge corpora.
 * These are deliberately tiny so every entry can be inspected. Token IDs produced with them
 * will not match GPT, BERT, Llama or any other real model.
 */

/**
 * Training text for BPE. The lab learns its merge rules from this text in the browser, so
 * the merges are real BPE output, just from a very small corpus.
 */
export const BPE_TRAINING_TEXT = `The tokenizer reads the text and splits the text into tokens.
Tokens are the pieces a transformer reads, not words.
A token can be a word, part of a word, or a single character.
The transformer turns each token into a vector.
Tokenization comes before the transformer sees any text.
The tokenizer learns its pieces from training text.
Frequent words become single tokens; rare words are split into smaller pieces.
Repeated words such as token, tokens, tokenizer and tokenization share pieces.
Lower, lowest and slower share the piece low.
In 2024, GPT and BERT models used different tokenizers.
Numbers such as 2024 and 128000 are split into digits or groups of digits.
def tokenize(text):
    return text.split()
for token in tokens:
    print(token)
नमस्ते दुनिया। यह एक वाक्य है। हिंदी में भी टोकन होते हैं।
Hello world! Tokens are fun to explore.`;

/** Upper bound on learned merges; training also stops when no pair occurs at least twice. */
export const BPE_MAX_MERGES = 200;

const LOWERCASE = Array.from("abcdefghijklmnopqrstuvwxyz");
const DIGITS = Array.from("0123456789");
const PUNCTUATION = Array.from(".,!?;:'\"()[]{}-_=+*/\\<>@#$%&`~|^—…");

/** WordPiece (lowercased, BERT-style). Every lowercase ASCII word can be spelled from single letters. */
export const WORDPIECE_SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] as const;
export const WORDPIECE_UNKNOWN = "[UNK]";

const WORDPIECE_WORDS = [
  "the", "a", "an", "and", "are", "is", "it", "in", "on", "of", "to", "not", "no", "i", "you", "we",
  "they", "this", "that", "with", "for", "from", "by", "as", "at", "be", "or", "but", "can", "what",
  "wait", "hello", "world", "love", "fun", "new", "low", "read", "word", "token", "text", "model",
  "learn", "transform", "process", "split", "def", "return", "print", "matter", "punct", "number",
  "piece", "small", "language", "explore", "train", "sentence", "play", "gpt", "un", "re", "pre", "trans",
];

const WORDPIECE_CONTINUATIONS = [
  "s", "es", "er", "ers", "ed", "ing", "ize", "izer", "ization", "ized", "ation", "ly", "est", "able",
  "ness", "ion", "ions", "ment", "ful", "al", "ity", "ive",
];

export const WORDPIECE_VOCABULARY: readonly string[] = [
  ...WORDPIECE_SPECIAL_TOKENS,
  ...PUNCTUATION,
  ...DIGITS,
  ...LOWERCASE,
  ...WORDPIECE_WORDS,
  ...DIGITS.map((digit) => `##${digit}`),
  ...LOWERCASE.map((letter) => `##${letter}`),
  ...WORDPIECE_CONTINUATIONS.map((piece) => `##${piece}`),
];

/** Word-level (lowercased). Anything not listed here becomes [UNK]. */
export const WORD_SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"] as const;
export const WORD_UNKNOWN = "[UNK]";

export const WORD_VOCABULARY: readonly string[] = [
  ...WORD_SPECIAL_TOKENS,
  ...[".", ",", "!", "?", ";", ":", "'", '"', "(", ")", "-", "—", "…", "।"],
  "the", "a", "an", "and", "are", "is", "it", "in", "on", "of", "to", "not", "no", "i", "you", "we",
  "they", "this", "that", "with", "for", "from", "by", "as", "at", "be", "or", "but", "can", "what",
  "wait", "hello", "world", "love", "fun", "new", "low", "lower", "lowest", "read", "reads", "word",
  "words", "token", "tokens", "tokenizer", "text", "model", "models", "learn", "learns", "transformer",
  "transformers", "process", "processed", "split", "def", "return", "print", "matter", "punctuation",
  "number", "numbers", "piece", "pieces", "small", "language", "explore", "sentence", "gpt",
  "नमस्ते", "दुनिया", "यह", "एक", "है",
];

/** Character-level: ASCII printable characters, tab, newline and the Devanagari block. */
export const CHARACTER_SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"] as const;
export const CHARACTER_UNKNOWN = "[UNK]";

function range(from: number, to: number): string[] {
  return Array.from({ length: to - from + 1 }, (_, index) => String.fromCodePoint(from + index));
}

export const CHARACTER_VOCABULARY: readonly string[] = [
  ...CHARACTER_SPECIAL_TOKENS,
  "\t",
  "\n",
  ...range(0x20, 0x7e),
  ...range(0x0900, 0x097f),
];

/**
 * Unigram pieces with log probabilities. The scores are hand-assigned for teaching, not
 * learned from data. ▁ marks the start of a word (SentencePiece's "metaspace").
 * Note "▁transformer": the best total is ▁trans + former, while greedy longest-match
 * takes ▁transform first. That contrast is intentional.
 */
export const UNIGRAM_SPECIAL_TOKENS = ["<unk>", "<s>", "</s>"] as const;
export const UNIGRAM_UNKNOWN = "<unk>";

const UNIGRAM_WORD_PIECES: readonly (readonly [string, number])[] = [
  ["▁the", -3.2], ["▁The", -4.5], ["▁a", -4.0], ["▁and", -4.2], ["▁is", -4.3], ["▁are", -5.0],
  ["▁not", -5.2], ["▁to", -4.1], ["▁in", -4.4], ["▁In", -6.0], ["▁of", -4.2], ["▁it", -5.0],
  ["▁what", -6.0], ["▁wait", -7.5], ["▁Wait", -8.0], ["▁Hello", -7.0], ["▁world", -6.5],
  ["▁fun", -7.5], ["▁love", -7.0], ["▁token", -5.5], ["▁tokens", -6.0], ["▁Token", -7.5],
  ["▁Tokens", -8.0], ["token", -7.0], ["▁trans", -6.0], ["former", -6.5], ["▁transform", -9.0],
  ["▁read", -6.5], ["▁reads", -8.5], ["▁word", -6.5], ["▁words", -7.2], ["ization", -6.0],
  ["ize", -6.5], ["izer", -7.0], ["ized", -7.5], ["ation", -5.5], ["er", -4.0], ["ed", -4.5],
  ["ing", -4.8], ["est", -5.5], ["▁un", -5.5], ["▁low", -7.0], ["▁process", -7.0], ["▁def", -8.0],
  ["▁return", -8.0], ["▁text", -6.5], ["text", -8.0], ["split", -8.5], ["▁punct", -9.0],
  ["uation", -9.0], ["▁matter", -8.0], ["▁GPT", -9.0], ["▁20", -7.0], ["24", -8.0], ["▁1", -6.5],
  ["28", -8.0], ["000", -7.5], ["▁explore", -9.0], ["▁Tok", -9.5], ["ens", -7.0],
];

function singlePieces(characters: readonly string[], score: number): [string, number][] {
  return characters.map((char) => [char, score]);
}

export const UNIGRAM_PIECES: readonly (readonly [string, number])[] = [
  ["▁", -3.0],
  ...singlePieces([".", ",", "!", "?"], -4.5),
  ["s", -4.5],
  ...singlePieces(Array.from("aeiou"), -6.0),
  ...singlePieces(Array.from("bcdfghjklmnpqrtvwxyz"), -6.5),
  ...singlePieces(Array.from("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), -8.5),
  ...singlePieces(DIGITS, -7.0),
  ...singlePieces(Array.from(";:'\"()[]{}-_=+*/\\<>@#$%&`~|^—…"), -7.0),
  ...UNIGRAM_WORD_PIECES,
];
