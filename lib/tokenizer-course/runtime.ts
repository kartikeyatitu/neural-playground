/**
 * The Implementation Lab's execution layer. Each lesson has:
 * - a runner: runs the lesson's real, compiled implementation on the learner's input;
 * - tests: concrete calls with expected results, run both in the browser and by Vitest.
 *
 * No code is evaluated from strings: learners choose inputs, not code.
 */
import {
  buildVocabulary,
  characterFrequencies,
  countUnknown,
  decodeSkippingUnknown,
  extendVocabulary,
  splitKeepingWhitespace,
  decodeIds,
  encodeTokens,
  lookupId,
  trainCharacterTokenizer,
  trainWordTokenizer,
  splitWords,
  whitespaceSplit,
  WORD_UNKNOWN,
  CHARACTER_UNKNOWN,
} from "./basics";
import {
  applyMergesInOrder,
  buildRanks,
  byteHex,
  byteSymbolsToText,
  bytesPerCharacter,
  encodeWord,
  mergePair,
  textToByteSymbols,
  trainBpe,
  trainByteLevelTokenizer,
  vocabularyAfterTraining,
} from "./bpe";
import {
  addBosEos,
  allSegmentations,
  firstMismatch,
  greedySegment,
  hasLoneSurrogate,
  padBatch,
  roundTrips,
  splitOnSpecialTokens,
  stripSpecialIds,
  viterbi,
  wordPiece,
  wordPieceIds,
} from "./subword";

export const LESSON_IDS = [
  "fundamentals",
  "vocabulary",
  "encoding-decoding",
  "character-level",
  "word-level",
  "bpe-training",
  "bpe-encoding",
  "byte-level-bpe",
  "wordpiece",
  "unigram",
  "special-tokens",
  "testing",
] as const;

export type LessonId = (typeof LESSON_IDS)[number];

// ── Fixed teaching data (shown to learners next to each runner) ─────────────────────

export const TOY_CORPUS = "the cat sat on the mat. the dog sat on the log.";

/** The same corpus as the Learn page's BPE worked example. */
export const LEARN_BPE_COUNTS: Readonly<Record<string, number>> = { hug: 10, pug: 5, pun: 12, bun: 4, hugs: 5 };

export const BYTE_CORPUS = "the cat sat on the mat. the hat is on the cat. the cat is fat. नमस्ते नमस्ते";
export const BYTE_MERGES = 30;

const LETTERS = Array.from("abcdefghijklmnopqrstuvwxyz");
export const WORDPIECE_TOKENS: readonly string[] = [
  "[PAD]", "[UNK]", "[CLS]", "[SEP]",
  "un", "play", "token", "the", "huge", "want",
  "##aff", "##able", "##ing", "##ed", "##s", "##ization", "##izer", "##ly",
  ...LETTERS,
  ...LETTERS.map((letter) => `##${letter}`),
];
export const WORDPIECE_VOCABULARY = buildVocabulary(WORDPIECE_TOKENS);

/** Hand-assigned log probabilities for teaching; not learned from data. */
export const UNIGRAM_SCORES: Readonly<Record<string, number>> = Object.assign(
  Object.create(null) as Record<string, number>,
  Object.fromEntries(LETTERS.map((letter) => [letter, -7])),
  { trans: -6, former: -6.5, transform: -9, er: -4, form: -6, un: -5, related: -7, relate: -6.5, d: -6, token: -5.5, s: -4.5, tokens: -6 },
);

export const SPECIAL_TOKENS = ["<|endoftext|>", "<pad>", "<bos>", "<eos>"] as const;
export const SPECIAL_IDS = { pad: 0, bos: 1, eos: 2 } as const;

// ── Runner output ───────────────────────────────────────────────────────────────────

export type RunValue =
  | { kind: "text"; text: string }
  | { kind: "tokens"; tokens: readonly string[] }
  | { kind: "ids"; ids: readonly number[] }
  | { kind: "table"; columns: readonly string[]; rows: readonly (readonly string[])[] }
  | { kind: "check"; ok: boolean; text: string };

export interface RunRow {
  label: string;
  value: RunValue;
}

export interface LessonRunner {
  inputLabel: string;
  defaultInput: string;
  samples: readonly string[];
  /** The fixed data the runner uses, described for the learner. */
  fixture: string;
  run(input: string): RunRow[];
}

const text = (value: string): RunValue => ({ kind: "text", text: value });
const tokens = (value: readonly string[]): RunValue => ({ kind: "tokens", tokens: value });
const ids = (value: readonly number[]): RunValue => ({ kind: "ids", ids: value });
const check = (ok: boolean, message: string): RunValue => ({ kind: "check", ok, text: message });

/** Parses "hug:10 pug:5" into { hug: 10, pug: 5 }. */
export function parseWordCounts(input: string): Record<string, number> {
  const counts: Record<string, number> = Object.create(null);
  for (const part of input.split(/[\s,]+/)) {
    const match = /^(.+):(\d+)$/.exec(part);
    if (!match) continue;
    const word = match[1] ?? "";
    counts[word] = (counts[word] ?? 0) + Number(match[2]);
  }
  return counts;
}

const toyWords = trainWordTokenizer(TOY_CORPUS);
const toyCharacters = trainCharacterTokenizer(TOY_CORPUS);
let byteTokenizer: ReturnType<typeof trainByteLevelTokenizer> | undefined;
export function courseByteTokenizer() {
  byteTokenizer ??= trainByteLevelTokenizer(BYTE_CORPUS, BYTE_MERGES);
  return byteTokenizer;
}
/** The three merges from the Learn page: u+g, u+n, h+ug. */
const learnRanks = buildRanks(trainBpe(LEARN_BPE_COUNTS, 3));

export const RUNNERS: Readonly<Record<LessonId, LessonRunner>> = {
  fundamentals: {
    inputLabel: "Text",
    defaultInput: "Tokenizers turn  text into tokens.",
    samples: ["Hello world", "two  spaces\tand a tab", "naïve café 🙂"],
    fixture: "whitespaceSplit only; no vocabulary yet.",
    run: (input) => {
      const pieces = whitespaceSplit(input);
      const rejoined = pieces.join(" ");
      return [
        { label: "whitespaceSplit(text)", value: tokens(pieces) },
        { label: 'pieces.join(" ")', value: text(rejoined) },
        { label: "Lossless?", value: check(rejoined === input, rejoined === input ? "Joining gives back the exact input." : "Information was lost: the original spacing cannot be recovered.") },
      ];
    },
  },
  vocabulary: {
    inputLabel: "Tokens, separated by spaces",
    defaultInput: "[UNK] the cat sat on the mat",
    samples: ["a b a c", "constructor __proto__ toString", "🙂 é e"],
    fixture: "buildVocabulary over your tokens, in order.",
    run: (input) => {
      const list = whitespaceSplit(input);
      const vocabulary = buildVocabulary(list);
      return [
        { label: "Vocabulary (ID → token)", value: { kind: "table", columns: ["ID", "Token"], rows: vocabulary.idToToken.map((token, id) => [String(id), token]) } },
        { label: "Duplicates skipped", value: text(String(list.length - vocabulary.idToToken.length)) },
        { label: 'lookupId(vocabulary, "constructor")', value: text(String(lookupId(vocabulary, "constructor"))) },
      ];
    },
  },
  "encoding-decoding": {
    inputLabel: "Sentence",
    defaultInput: "the cat sat on the rug",
    samples: ["the dog sat on the mat", "a bird sat"],
    fixture: `Vocabulary: [UNK] plus every whitespace-separated word of “${TOY_CORPUS}”.`,
    run: (input) => {
      const vocabulary = buildVocabulary(["[UNK]", ...whitespaceSplit(TOY_CORPUS)]);
      const pieces = whitespaceSplit(input);
      const encoded = encodeTokens(pieces, vocabulary, "[UNK]");
      const decoded = decodeIds(encoded, vocabulary, " ");
      return [
        { label: "Tokens", value: tokens(pieces) },
        { label: "encodeTokens → IDs", value: ids(encoded) },
        { label: "decodeIds(ids, vocabulary, ' ')", value: text(decoded) },
        { label: "Round trip", value: check(decoded === pieces.join(" "), decoded === pieces.join(" ") ? "Decoded text matches the tokens." : "Unknown words came back as [UNK].") },
      ];
    },
  },
  "character-level": {
    inputLabel: "Text",
    defaultInput: "the bat sat",
    samples: ["cat 🙂", "THE CAT"],
    fixture: `Trained on “${TOY_CORPUS}” (${toyCharacters.vocabulary.idToToken.length} entries including [UNK]).`,
    run: (input) => {
      const encoded = toyCharacters.encode(input);
      const decoded = toyCharacters.decode(encoded);
      return [
        { label: "Array.from(text)", value: tokens(Array.from(input)) },
        { label: "encode → IDs", value: ids(encoded) },
        { label: "decode → text", value: text(decoded) },
        { label: "Round trip", value: check(decoded === input, decoded === input ? "Every character is in the vocabulary." : `Unseen characters became ${CHARACTER_UNKNOWN}.`) },
      ];
    },
  },
  "word-level": {
    inputLabel: "Sentence",
    defaultInput: "The cat sat on the sofa!",
    samples: ["the dog sat.", "Cats sat on mats"],
    fixture: `Trained on “${TOY_CORPUS}” (${toyWords.vocabulary.idToToken.length} entries including [UNK]).`,
    run: (input) => {
      const encoded = toyWords.encode(input);
      const decoded = toyWords.decode(encoded);
      return [
        { label: "splitWords(text)", value: tokens(splitWords(input)) },
        { label: "encode → IDs", value: ids(encoded) },
        { label: "decode → text", value: text(decoded) },
        { label: "Unknown words", value: text(String(countUnknown(encoded, toyWords.vocabulary, WORD_UNKNOWN))) },
        { label: "Round trip", value: check(decoded === input, decoded === input ? "Exact match." : "Lossy: case, spacing and unknown words are not restored.") },
      ];
    },
  },
  "bpe-training": {
    inputLabel: "Word counts (word:count)",
    defaultInput: "hug:10 pug:5 pun:12 bun:4 hugs:5",
    samples: ["low:5 lower:2 newest:6 widest:3", "aaab:3 aab:2"],
    fixture: "trainBpe(wordCounts, 10): at most 10 merges; stops when no pair occurs twice.",
    run: (input) => {
      const merges = trainBpe(parseWordCounts(input), 10);
      return [
        {
          label: "Learned merges, in order",
          value: { kind: "table", columns: ["Rank", "Pair", "New symbol", "Count"], rows: merges.map((merge, index) => [String(index + 1), `${merge.left} + ${merge.right}`, merge.left + merge.right, String(merge.count)]) },
        },
      ];
    },
  },
  "bpe-encoding": {
    inputLabel: "Word",
    defaultInput: "hugs",
    samples: ["bug", "pungs", "mug"],
    fixture: "The three merges from the Learn page (u+g, u+n, h+ug), learned from hug ×10, pug ×5, pun ×12, bun ×4, hugs ×5.",
    run: (input) => {
      const trace: string[][] = [];
      const result = encodeWord(input.trim(), learnRanks, trace);
      return [
        { label: "Start: Array.from(word)", value: tokens(Array.from(input.trim())) },
        { label: "After each merge", value: { kind: "table", columns: ["Step", "Symbols"], rows: trace.map((symbols, index) => [String(index + 1), symbols.join(" · ")]) } },
        { label: "Final tokens", value: tokens(result) },
      ];
    },
  },
  "byte-level-bpe": {
    inputLabel: "Text",
    defaultInput: "the café 🙂",
    samples: ["नमस्ते", "the cat sat", "é vs é"],
    fixture: `Trained on a short English and Hindi text with ${BYTE_MERGES} merges, plus all 256 bytes.`,
    run: (input) => {
      const tokenizer = courseByteTokenizer();
      const pieces = tokenizer.tokenize(input);
      const encoded = tokenizer.encode(input);
      const firstBytes = textToByteSymbols(input).slice(0, 2);
      return [
        { label: "UTF-8 bytes (hex)", value: tokens(textToByteSymbols(input).map(byteHex)) },
        { label: "Byte-level tokens (hex)", value: tokens(pieces.map(byteHex)) },
        { label: "IDs", value: ids(encoded) },
        { label: "decode(encode(text))", value: text(tokenizer.decode(encoded)) },
        { label: "Round trip", value: check(roundTrips(tokenizer, input), roundTrips(tokenizer, input) ? "Exact match: no [UNK] needed." : "Mismatch: the input was not valid Unicode text.") },
        { label: "Decoding only the first 2 bytes", value: text(JSON.stringify(byteSymbolsToText(firstBytes))) },
      ];
    },
  },
  wordpiece: {
    inputLabel: "Word",
    defaultInput: "unaffable",
    samples: ["tokenization", "playing", "naïve"],
    fixture: `Vocabulary of ${WORDPIECE_TOKENS.length} entries: a–z, ##a–##z and a few whole pieces such as un, play, ##aff, ##able.`,
    run: (input) => {
      const word = input.trim().toLowerCase();
      return [
        { label: "wordPiece(word, vocabulary)", value: tokens(wordPiece(word, WORDPIECE_VOCABULARY)) },
        { label: "IDs", value: ids(wordPieceIds(word, WORDPIECE_VOCABULARY)) },
      ];
    },
  },
  unigram: {
    inputLabel: "Word (lowercase letters)",
    defaultInput: "transformer",
    samples: ["unrelated", "tokens", "trans"],
    fixture: "Hand-assigned scores: every letter −7, plus trans −6, former −6.5, transform −9, er −4, un −5, related −7 and others.",
    run: (input) => {
      const word = input.trim().toLowerCase();
      const best = viterbi(word, UNIGRAM_SCORES);
      const greedy = greedySegment(word, UNIGRAM_SCORES);
      const describe = (segmentation: ReturnType<typeof viterbi>) =>
        segmentation ? [segmentation.pieces.join(" | "), String(segmentation.score)] : ["no segmentation (a character has no piece)", "–"];
      const rows: RunRow[] = [
        {
          label: "viterbi vs greedy longest match",
          value: { kind: "table", columns: ["Method", "Pieces", "Score"], rows: [["viterbi", ...describe(best)], ["greedy", ...describe(greedy)]] },
        },
      ];
      if (Array.from(word).length <= 12) {
        const all = allSegmentations(word, UNIGRAM_SCORES);
        rows.push({
          label: `All ${all.length} segmentations (best 6)`,
          value: { kind: "table", columns: ["Pieces", "Score"], rows: all.slice(0, 6).map((s) => [s.pieces.join(" | "), String(s.score)]) },
        });
      } else {
        rows.push({ label: "Brute force", value: text("Skipped: more than 12 characters would mean thousands of paths.") });
      }
      return rows;
    },
  },
  "special-tokens": {
    inputLabel: "Text (may contain <|endoftext|>)",
    defaultInput: "Hello<|endoftext|>World",
    samples: ["no specials here", "<bos>start", "<|endoftext|><|endoftext|>"],
    fixture: "Specials: <|endoftext|>, <pad> (ID 0), <bos> (ID 1), <eos> (ID 2). Ordinary text is shown as its characters.",
    run: (input) => {
      const parts = splitOnSpecialTokens(input, SPECIAL_TOKENS);
      const body = Array.from(input.replace(/<\|endoftext\|>|<pad>|<bos>|<eos>/g, "")).map((char) => char.codePointAt(0) ?? 0);
      const framed = addBosEos(body.slice(0, 5), SPECIAL_IDS);
      const batch = padBatch([framed, addBosEos([104, 105], SPECIAL_IDS)], SPECIAL_IDS.pad);
      return [
        { label: "splitOnSpecialTokens", value: { kind: "table", columns: ["Part", "Special?"], rows: parts.map((part) => [part.text, part.special ? "yes" : "no"]) } },
        { label: "addBosEos(first 5 code points)", value: ids(framed) },
        { label: "padBatch: ids", value: { kind: "table", columns: ["Sequence", "IDs"], rows: batch.ids.map((row, index) => [String(index + 1), row.join(", ")]) } },
        { label: "padBatch: attention mask", value: { kind: "table", columns: ["Sequence", "Mask"], rows: batch.attentionMask.map((row, index) => [String(index + 1), row.join(", ")]) } },
      ];
    },
  },
  testing: {
    inputLabel: "Text to test",
    defaultInput: "The cat 🙂 sat!",
    samples: ["", "   ", "café", "x\uD800y"],
    fixture: "Runs roundTrips() for the character-level, word-level and byte-level tokenizers from earlier lessons.",
    run: (input) => {
      const rows: string[][] = [
        ["Character-level", roundTrips(toyCharacters, input) ? "pass" : "fail"],
        ["Word-level", roundTrips(toyWords, input) ? "pass" : "fail"],
        ["Byte-level BPE", roundTrips(courseByteTokenizer(), input) ? "pass" : "fail"],
      ];
      return [
        { label: "roundTrips(tokenizer, text)", value: { kind: "table", columns: ["Tokenizer", "Result"], rows } },
        { label: "Contains a lone surrogate?", value: check(!hasLoneSurrogate(input), hasLoneSurrogate(input) ? "Yes: not valid Unicode, so even byte-level cannot round-trip it." : "No: the text is valid Unicode.") },
      ];
    },
  },
};

// ── Tests ───────────────────────────────────────────────────────────────────────────

export interface LessonTest {
  /** The call, as shown to the learner. */
  call: string;
  /** Why this case matters. */
  why: string;
  run: () => unknown;
  expected: unknown;
}

const wp = WORDPIECE_VOCABULARY;

export const LESSON_TESTS: Readonly<Record<LessonId, readonly LessonTest[]>> = {
  fundamentals: [
    { call: 'whitespaceSplit("a b")', why: "Basic split", run: () => whitespaceSplit("a b"), expected: ["a", "b"] },
    { call: 'whitespaceSplit("  a\\t\\nb  ")', why: "Any whitespace run, leading and trailing", run: () => whitespaceSplit("  a\t\nb  "), expected: ["a", "b"] },
    { call: 'whitespaceSplit("")', why: "Empty input", run: () => whitespaceSplit(""), expected: [] },
    { call: 'splitKeepingWhitespace("a  b").join("")', why: "Exercise: a lossless splitter", run: () => splitKeepingWhitespace("a  b").join(""), expected: "a  b" },
  ],
  vocabulary: [
    { call: 'buildVocabulary(["a", "b", "a"]).idToToken', why: "Duplicates keep their first ID", run: () => buildVocabulary(["a", "b", "a"]).idToToken, expected: ["a", "b"] },
    { call: 'lookupId(buildVocabulary(["x"]), "constructor")', why: "Object keys are not tokens", run: () => lookupId(buildVocabulary(["x"]), "constructor") ?? null, expected: null },
    { call: 'lookupId(buildVocabulary(["__proto__"]), "__proto__")', why: "Unusual tokens are safe keys", run: () => lookupId(buildVocabulary(["__proto__"]), "__proto__"), expected: 0 },
    { call: 'extendVocabulary(vocab(["a", "b"]), ["c", "a"]).idToToken', why: "Exercise: existing IDs never change", run: () => extendVocabulary(buildVocabulary(["a", "b"]), ["c", "a"]).idToToken, expected: ["a", "b", "c"] },
  ],
  "encoding-decoding": [
    { call: 'encodeTokens(["b", "z"], vocab(["[UNK]", "a", "b"]), "[UNK]")', why: "Unknown token fallback", run: () => encodeTokens(["b", "z"], buildVocabulary(["[UNK]", "a", "b"]), "[UNK]"), expected: [2, 0] },
    { call: 'decodeIds([1, 2], vocab(["[UNK]", "a", "b"]), "-")', why: "Separator between tokens", run: () => decodeIds([1, 2], buildVocabulary(["[UNK]", "a", "b"]), "-"), expected: "a-b" },
    { call: 'decodeIds([9], vocab(["a"]))', why: "Out-of-range IDs throw", run: () => { try { decodeIds([9], buildVocabulary(["a"])); return "no error"; } catch (error) { return (error as Error).name; } }, expected: "RangeError" },
    { call: 'decodeSkippingUnknown([1, 0, 2], vocab(["[UNK]", "a", "b"]), "[UNK]", " ")', why: "Exercise: drop unknown tokens", run: () => decodeSkippingUnknown([1, 0, 2], buildVocabulary(["[UNK]", "a", "b"]), "[UNK]", " "), expected: "a b" },
  ],
  "character-level": [
    { call: 'trainCharacterTokenizer("ab").encode("ba")', why: "IDs in first-seen order after [UNK]", run: () => trainCharacterTokenizer("ab").encode("ba"), expected: [2, 1] },
    { call: 'trainCharacterTokenizer("ab").encode("🙂")', why: "One emoji is one code point, not two UTF-16 units", run: () => trainCharacterTokenizer("ab").encode("🙂"), expected: [0] },
    { call: 'roundTrips(trainCharacterTokenizer("héllo 🙂"), "olé 🙂")', why: "Round trip when all characters are known", run: () => roundTrips(trainCharacterTokenizer("héllo 🙂"), "olé 🙂"), expected: true },
    { call: 'characterFrequencies("abca")', why: "Exercise: most frequent first", run: () => characterFrequencies("abca"), expected: [["a", 2], ["b", 1], ["c", 1]] },
  ],
  "word-level": [
    { call: 'splitWords("Hi, there!")', why: "Lowercase; punctuation becomes separate tokens", run: () => splitWords("Hi, there!"), expected: ["hi", ",", "there", "!"] },
    { call: 'trainWordTokenizer("a b a", 2).vocabulary.idToToken', why: "minCount drops rare words", run: () => trainWordTokenizer("a b a", 2).vocabulary.idToToken, expected: ["[UNK]", "a"] },
    { call: 'countUnknown(t.encode("the cow"), …)', why: "Exercise: count unknown words", run: () => countUnknown(toyWords.encode("the cow"), toyWords.vocabulary, WORD_UNKNOWN), expected: 1 },
  ],
  "bpe-training": [
    {
      call: "trainBpe(Learn page corpus, 3)",
      why: "Reproduces the Learn page's worked example",
      run: () => trainBpe(LEARN_BPE_COUNTS, 3).map((merge) => [merge.left + merge.right, merge.count]),
      expected: [["ug", 20], ["un", 16], ["hug", 15]],
    },
    { call: 'mergePair(["a","a","a"], {left:"a", right:"a"})', why: "Non-overlapping, left to right", run: () => mergePair(["a", "a", "a"], { left: "a", right: "a" }), expected: ["aa", "a"] },
    { call: 'trainBpe({ ab: 1 }, 5)', why: "Stops when no pair occurs twice", run: () => trainBpe({ ab: 1 }, 5), expected: [] },
    { call: "vocabularyAfterTraining(Learn page corpus, 3)", why: "Exercise: 7 characters + 3 merges", run: () => vocabularyAfterTraining(LEARN_BPE_COUNTS, 3), expected: ["b", "g", "h", "n", "p", "s", "u", "ug", "un", "hug"] },
  ],
  "bpe-encoding": [
    { call: 'encodeWord("hugs", ranks)', why: "Learn page: hugs → hug + s", run: () => encodeWord("hugs", learnRanks), expected: ["hug", "s"] },
    { call: 'encodeWord("bug", ranks)', why: "Learn page: bug → b + ug", run: () => encodeWord("bug", learnRanks), expected: ["b", "ug"] },
    { call: 'encodeWord("mug", ranks)', why: "m was never seen: it stays a lone symbol (would map to [UNK])", run: () => encodeWord("mug", learnRanks), expected: ["m", "ug"] },
    { call: 'applyMergesInOrder("hugs", merges)', why: "Exercise: the naive encoder agrees here", run: () => applyMergesInOrder("hugs", trainBpe(LEARN_BPE_COUNTS, 3)), expected: ["hug", "s"] },
  ],
  "byte-level-bpe": [
    { call: 'textToByteSymbols("é").map(byteHex)', why: "é is two UTF-8 bytes", run: () => textToByteSymbols("é").map(byteHex), expected: ["c3", "a9"] },
    { call: "byteSymbolsToText(first byte of é)", why: "A partial character decodes to U+FFFD", run: () => byteSymbolsToText(textToByteSymbols("é").slice(0, 1)), expected: "�" },
    { call: 'roundTrips(byteTokenizer, "नमस्ते 🙂 ∑")', why: "Any valid text round-trips; no [UNK]", run: () => roundTrips(courseByteTokenizer(), "नमस्ते 🙂 ∑"), expected: true },
    { call: 'byteTokenizer.encode("zebra 🦓").includes(-1)', why: "Every token has an ID", run: () => courseByteTokenizer().encode("zebra 🦓").includes(-1), expected: false },
    { call: 'bytesPerCharacter("aé€🙂")', why: "Exercise: 1, 2, 3 and 4 bytes", run: () => bytesPerCharacter("aé€🙂"), expected: [["a", 1], ["é", 2], ["€", 3], ["🙂", 4]] },
  ],
  wordpiece: [
    { call: 'wordPiece("unaffable", vocab)', why: "The classic BERT example", run: () => wordPiece("unaffable", wp), expected: ["un", "##aff", "##able"] },
    { call: 'wordPiece("tokenization", vocab)', why: "Longest match first", run: () => wordPiece("tokenization", wp), expected: ["token", "##ization"] },
    { call: 'wordPiece("naïve", vocab)', why: "ï is missing, so the whole word is [UNK]", run: () => wordPiece("naïve", wp), expected: ["[UNK]"] },
    { call: 'wordPieceIds("plays", vocab)', why: "Exercise: pieces → IDs", run: () => wordPieceIds("plays", wp), expected: [lookupId(wp, "play"), lookupId(wp, "##s")] },
  ],
  unigram: [
    { call: 'viterbi("transformer", scores)', why: "Best total beats the longest first piece", run: () => viterbi("transformer", UNIGRAM_SCORES), expected: { pieces: ["trans", "former"], score: -12.5 } },
    { call: 'greedySegment("transformer", scores)', why: "Exercise: greedy takes transform first", run: () => greedySegment("transformer", UNIGRAM_SCORES), expected: { pieces: ["transform", "er"], score: -13 } },
    { call: 'viterbi("abc", scores).score === allSegmentations("abc", scores)[0].score', why: "Viterbi equals brute force", run: () => viterbi("unrelated", UNIGRAM_SCORES)?.score === allSegmentations("unrelated", UNIGRAM_SCORES)[0]?.score, expected: true },
    { call: 'viterbi("ab1", scores)', why: "Uncoverable input returns null", run: () => viterbi("ab1", UNIGRAM_SCORES), expected: null },
  ],
  "special-tokens": [
    {
      call: 'splitOnSpecialTokens("a<|endoftext|>b", specials)',
      why: "Special tokens stay whole",
      run: () => splitOnSpecialTokens("a<|endoftext|>b", SPECIAL_TOKENS),
      expected: [{ text: "a", special: false }, { text: "<|endoftext|>", special: true }, { text: "b", special: false }],
    },
    { call: "addBosEos([7, 8], ids)", why: "BOS first, EOS last", run: () => addBosEos([7, 8], SPECIAL_IDS), expected: [1, 7, 8, 2] },
    { call: "padBatch([[5, 6, 7], [5]], 0)", why: "Padding and attention mask", run: () => padBatch([[5, 6, 7], [5]], 0), expected: { ids: [[5, 6, 7], [5, 0, 0]], attentionMask: [[1, 1, 1], [1, 0, 0]] } },
    { call: "stripSpecialIds([1, 7, 8, 2, 0], [0, 1, 2])", why: "Exercise: remove specials before display", run: () => stripSpecialIds([1, 7, 8, 2, 0], [0, 1, 2]), expected: [7, 8] },
  ],
  testing: [
    { call: 'roundTrips(byteTokenizer, "")', why: "Empty string", run: () => roundTrips(courseByteTokenizer(), ""), expected: true },
    { call: 'roundTrips(byteTokenizer, "a\\r\\n\\tb  ")', why: "Control characters and trailing spaces", run: () => roundTrips(courseByteTokenizer(), "a\r\n\tb  "), expected: true },
    { call: 'roundTrips(byteTokenizer, "e\\u0301")', why: "Combining marks are kept as written (no normalization)", run: () => roundTrips(courseByteTokenizer(), "é"), expected: true },
    { call: 'roundTrips(byteTokenizer, "x\\uD800y")', why: "A lone surrogate is not valid Unicode: TextEncoder writes U+FFFD", run: () => roundTrips(courseByteTokenizer(), "x\uD800y"), expected: false },
    { call: 'roundTrips(wordTokenizer, "The cat")', why: "Word-level is lossy by design", run: () => roundTrips(toyWords, "The cat"), expected: false },
    { call: 'firstMismatch("The cat", toyWords.decode(toyWords.encode("The cat")))', why: "Exercise: locate the first difference", run: () => firstMismatch("The cat", toyWords.decode(toyWords.encode("The cat"))), expected: 0 },
  ],
};

/** Deep equality for plain JSON-like values, used by the browser test runner. */
export function sameValue(actual: unknown, expected: unknown): boolean {
  return JSON.stringify(actual) === JSON.stringify(expected);
}

