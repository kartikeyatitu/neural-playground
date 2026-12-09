/**
 * Written content for the Tokenization Implementation Lab. Code is not written here: lessons
 * reference regions of lib/tokenizer-course/*.ts by name (see code-snippets.generated.ts),
 * and their runnable examples and tests live in lib/tokenizer-course/runtime.ts.
 * Inline `code` in text renders as code.
 */
import type { LessonId } from "../../../lib/tokenizer-course/runtime";

export interface QuizQuestion {
  question: string;
  options: readonly string[];
  /** Index of the correct option. */
  answer: number;
  explanation: string;
}

export interface ImplementLesson {
  id: LessonId;
  title: string;
  /** One line for the lesson list. */
  summary: string;
  objective: string;
  problem: string;
  explanation: readonly string[];
  pseudocode: string;
  /** Snippet names, shown in order. */
  code: readonly string[];
  functions: readonly { name: string; description: string }[];
  edgeCases: readonly string[];
  complexity: { time: string; space: string; note: string };
  quiz: readonly QuizQuestion[];
  exercise: { prompt: string; hint: string; solution: string };
}

export const LESSONS: readonly ImplementLesson[] = [
  {
    id: "fundamentals",
    title: "Tokenizer fundamentals",
    summary: "The encode/decode contract",
    objective: "Describe what every tokenizer must do, and see why naive splitting loses information.",
    problem: "Define a common interface for tokenizers, and write the simplest possible splitter to see what it gets right and wrong.",
    explanation: [
      "A tokenizer has two jobs. `encode` turns text into a list of integer IDs the model can read; `decode` turns IDs back into text. Everything else (vocabularies, merges, scores) exists to make those two functions work well.",
      "A good tokenizer is usually lossless: `decode(encode(text))` gives back exactly the original text. Splitting on whitespace is a natural first attempt, but it throws the whitespace away, so double spaces, tabs and newlines cannot be restored.",
      "Splitting is also only half of the job. To produce IDs we still need a vocabulary, which is the next lesson.",
    ],
    pseudocode: `interface Tokenizer:
  encode(text) -> list of IDs
  decode(ids)  -> text

whitespaceSplit(text):
  split text at every run of whitespace
  remove empty pieces
  return the pieces`,
    code: ["tokenizer-interface", "whitespace-split"],
    functions: [
      { name: "Tokenizer", description: "The contract every tokenizer in this course implements: encode and decode." },
      { name: "whitespaceSplit", description: "Splits on any run of whitespace (`\\s+`) and filters out the empty strings that leading or trailing whitespace would create." },
    ],
    edgeCases: [
      "Empty string: returns no pieces.",
      "Leading, trailing and repeated whitespace: dropped, so the split is lossy.",
      "Punctuation stays attached to words (`tokens.`), which inflates the number of distinct pieces.",
    ],
    complexity: { time: "O(n) for n characters.", space: "O(n) for the pieces.", note: "Every tokenizer must at least read its input once, so O(n) is the floor." },
    quiz: [
      {
        question: "Why is `whitespaceSplit` not a lossless tokenizer?",
        options: ["It is too slow", "Joining the pieces cannot restore the original whitespace", "It splits emoji in half", "It lowercases text"],
        answer: 1,
        explanation: "The whitespace itself is discarded, so `\"a  b\"` and `\"a b\"` produce the same pieces.",
      },
    ],
    exercise: {
      prompt: "Write `splitKeepingWhitespace` so that joining its pieces with \"\" always gives back the input.",
      hint: "Match runs of whitespace and runs of non-whitespace, and keep both.",
      solution: "exercise-split-keeping-whitespace",
    },
  },
  {
    id: "vocabulary",
    title: "Vocabulary representation",
    summary: "Two-way token ↔ ID lookup",
    objective: "Build a vocabulary that maps tokens to IDs and IDs back to tokens, safely and in constant time.",
    problem: "Given a list of tokens, assign each distinct token a stable integer ID and support lookups in both directions.",
    explanation: [
      "A vocabulary is a numbered list of every token a tokenizer can produce. The ID is simply the position in that list, so ID → token is an array index.",
      "Token → ID needs a lookup table. A plain JavaScript object is fast, but `{}` inherits keys such as `constructor` and `toString`, so `lookup[\"constructor\"]` would return a function instead of undefined. `Object.create(null)` creates an object with no inherited keys, and `Object.hasOwn` checks only real entries.",
      "IDs must never change once a model is trained on them: the model's embedding table has one row per ID. That is why duplicates keep their first ID and new tokens are only ever appended.",
    ],
    pseudocode: `buildVocabulary(tokens):
  tokenToId = empty lookup with no inherited keys
  idToToken = empty list
  for each token in tokens:
    if token already in tokenToId: skip it
    tokenToId[token] = length of idToToken
    append token to idToToken`,
    code: ["vocabulary"],
    functions: [
      { name: "buildVocabulary", description: "Assigns IDs in order of first appearance; duplicates are skipped so IDs stay stable." },
      { name: "lookupId", description: "Token → ID, or undefined. Uses `Object.hasOwn`, so inherited keys never match." },
    ],
    edgeCases: [
      "Tokens named `constructor` or `__proto__`: handled by the prototype-free object.",
      "Duplicate tokens: keep their first ID.",
      "Empty list: an empty vocabulary.",
    ],
    complexity: { time: "O(T) to build from T tokens; O(1) average per lookup.", space: "O(V) for V distinct tokens (both directions).", note: "Lookups hash the token string, so each costs time proportional to the token's length." },
    quiz: [
      {
        question: "Why use `Object.create(null)` instead of `{}` for token → ID?",
        options: ["It is faster to create", "It has no inherited keys like `constructor`", "It sorts keys", "It allows number keys"],
        answer: 1,
        explanation: "With `{}`, looking up the token `constructor` finds Object.prototype.constructor. A prototype-free object only contains what you put in.",
      },
    ],
    exercise: {
      prompt: "Write `extendVocabulary`, taking a vocabulary and a list of tokens, that adds new tokens without changing any existing ID.",
      hint: "Rebuild from the old list followed by the new tokens; duplicates keep their first ID.",
      solution: "exercise-extend-vocabulary",
    },
  },
  {
    id: "encoding-decoding",
    title: "Encoding and decoding",
    summary: "Tokens → IDs → text",
    objective: "Implement encode and decode on top of a vocabulary, including the unknown-token fallback.",
    problem: "Convert a list of tokens into IDs (using an unknown token for anything missing), and convert IDs back into text.",
    explanation: [
      "Encoding looks up each token's ID. A token that is not in the vocabulary cannot be given its own ID, so it is replaced by a reserved unknown token, often written `[UNK]`. That replacement is permanent: decoding produces `[UNK]`, not the original word.",
      "Decoding looks up each ID's token and joins them. Whether to join with nothing, a space, or something else depends on how the tokens were split: word-level tokens need spaces, subword tokens usually carry their own.",
      "An ID outside the vocabulary is a bug, not unknown text, so decoding throws instead of guessing.",
    ],
    pseudocode: `encodeTokens(tokens, vocabulary, unknownToken):
  unknownId = vocabulary id of unknownToken (must exist)
  return [ id of token, or unknownId if missing  for each token ]

decodeIds(ids, vocabulary, separator):
  for each id: token = vocabulary.idToToken[id], error if missing
  return tokens joined with separator`,
    code: ["encode-decode"],
    functions: [
      { name: "encodeTokens", description: "Maps each token to its ID, falling back to the unknown token's ID." },
      { name: "decodeIds", description: "Maps IDs back to tokens and joins them; throws a RangeError for IDs the vocabulary does not contain." },
    ],
    edgeCases: [
      "The unknown token itself is missing from the vocabulary: encoding throws, because there is nothing safe to fall back to.",
      "Out-of-range ID: decoding throws a RangeError.",
      "Empty input: encodes to [] and decodes to \"\".",
    ],
    complexity: { time: "O(T) lookups to encode T tokens; O(I) to decode I IDs.", space: "O(T) for the output.", note: "Both directions are linear once the vocabulary exists." },
    quiz: [
      {
        question: "After encoding `cow` as `[UNK]`, what does decoding give?",
        options: ["cow", "[UNK]", "An error", "An empty string"],
        answer: 1,
        explanation: "The ID only says “unknown”. The original word is not stored anywhere, so it cannot come back.",
      },
    ],
    exercise: {
      prompt: "Write `decodeSkippingUnknown`, a variant of `decodeIds` that leaves unknown tokens out of the decoded text.",
      hint: "Filter out the unknown token's ID before calling decodeIds.",
      solution: "exercise-decode-skipping-unknown",
    },
  },
  {
    id: "character-level",
    title: "Character-level tokenization",
    summary: "One token per code point",
    objective: "Build a character-level tokenizer that splits by Unicode code point, not by UTF-16 unit.",
    problem: "Train a tokenizer whose vocabulary is every character in a corpus, then encode and decode new text with it.",
    explanation: [
      "A character-level tokenizer uses each character as a token. Its vocabulary is small and it rarely meets an unknown word, but sequences are long: every letter costs one token.",
      "In JavaScript, “character” needs care. `\"🙂\".length` is 2 because strings are UTF-16, and `split(\"\")` cuts the emoji into two invalid halves. `Array.from(text)` iterates by Unicode code point, which is what this tokenizer uses.",
      "A code point is still not always what a reader sees as one character: an emoji with a skin tone, or the letter e followed by a combining accent, is several code points.",
    ],
    pseudocode: `trainCharacterTokenizer(corpus):
  vocabulary = buildVocabulary([UNK] + code points of corpus)
  encode(text) = encodeTokens(code points of text, vocabulary, UNK)
  decode(ids)  = decodeIds(ids, vocabulary, "")`,
    code: ["character-tokenizer"],
    functions: [
      { name: "trainCharacterTokenizer", description: "Builds the vocabulary from the corpus's code points and returns encode/decode functions that use it." },
      { name: "Array.from(text)", description: "Splits a string by code point, so emoji and other non-BMP characters stay whole." },
    ],
    edgeCases: [
      "Characters not in the corpus (including capitals, if the corpus was lowercase) become [UNK].",
      "Emoji: one code point, so one token (unless it has modifiers).",
      "Combining marks: `e` + U+0301 is two code points, so two tokens, while precomposed `é` is one.",
    ],
    complexity: { time: "O(n) to train on n characters and O(m) to encode m characters.", space: "O(V) for the vocabulary; V is at most the number of distinct characters.", note: "Short vocabularies, long sequences: the cost moves into the model, whose attention grows with sequence length." },
    quiz: [
      {
        question: "What does `\"🙂\".split(\"\")` return?",
        options: ["[\"🙂\"]", "Two invalid UTF-16 halves", "An empty array", "Four bytes"],
        answer: 1,
        explanation: "split(\"\") works on UTF-16 code units. The emoji is a surrogate pair, so it is cut into two halves that are not valid characters on their own.",
      },
    ],
    exercise: {
      prompt: "Write `characterFrequencies`, which takes a corpus and returns [character, count] pairs, most frequent first.",
      hint: "Count with a prototype-free object, remember first-seen order, then sort by count.",
      solution: "exercise-character-frequencies",
    },
  },
  {
    id: "word-level",
    title: "Word-level tokenization",
    summary: "Whole words and [UNK]",
    objective: "Build a word-level tokenizer and measure what it loses.",
    problem: "Split text into lowercase words and punctuation, keep words seen often enough, and encode everything else as [UNK].",
    explanation: [
      "Word-level tokenizers give each whole word its own ID. Sequences are short and each token is meaningful, but the vocabulary must be huge, and any word not seen in training becomes [UNK].",
      "The splitter uses a Unicode-aware pattern: runs of letters, marks and digits (`\\p{L}\\p{M}\\p{N}`) form words, and each other non-space character is its own token. Including `\\p{M}` keeps accents and Devanagari vowel signs attached to their letters.",
      "`minCount` drops rare words to keep the vocabulary small, which trades more [UNK]s for fewer parameters. Decoding joins words with spaces, so case, original spacing and unknown words are lost.",
    ],
    pseudocode: `splitWords(text):
  lowercase the text
  match runs of letters/marks/digits, or single punctuation characters

trainWordTokenizer(corpus, minCount):
  count every word in splitWords(corpus)
  keep words with count >= minCount, in first-seen order
  vocabulary = buildVocabulary([UNK] + kept words)`,
    code: ["word-tokenizer"],
    functions: [
      { name: "splitWords", description: "Lowercases, then splits into Unicode word runs and single punctuation characters." },
      { name: "trainWordTokenizer", description: "Counts words, applies minCount, and returns a tokenizer whose decode joins with spaces." },
    ],
    edgeCases: [
      "Unseen words and numbers become [UNK].",
      "`The` and `the` are the same token after lowercasing, so case cannot be restored.",
      "Punctuation is split off, so `sat.` becomes `sat` and `.`.",
    ],
    complexity: { time: "O(n) to split and count n characters.", space: "O(V) for V kept words.", note: "Real word-level vocabularies needed hundreds of thousands of entries and still met unknown words." },
    quiz: [
      {
        question: "Raising `minCount` from 1 to 2 will usually…",
        options: ["Increase the vocabulary", "Decrease the vocabulary and increase [UNK]s", "Make decoding lossless", "Change nothing"],
        answer: 1,
        explanation: "Words seen only once are dropped from the vocabulary, so they become [UNK] when encoded.",
      },
    ],
    exercise: {
      prompt: "Write `countUnknown`, taking IDs, a vocabulary and the unknown token, to measure how much a text loses.",
      hint: "Look up the unknown token's ID once, then count matching IDs.",
      solution: "exercise-count-unknown",
    },
  },
  {
    id: "bpe-training",
    title: "BPE training and merge learning",
    summary: "Learn merges from frequencies",
    objective: "Implement BPE training and reproduce the Learn page's worked example exactly.",
    problem: "Given words with counts, repeatedly merge the most frequent adjacent pair and record each merge in order.",
    explanation: [
      "BPE starts with every word split into characters. Each round it counts every adjacent pair, weighted by how often the word occurs, merges the most frequent pair everywhere, and records that merge. The ordered list of merges is the trained model.",
      "Working on distinct words with counts, rather than the raw text, is what makes training practical: `hug` ×10 is processed once with weight 10.",
      "Ties are broken by first occurrence here, so results are deterministic. Real implementations choose their own tie-break rules, which is one reason two BPE tokenizers trained on the same text can differ. Training stops after the requested number of merges or when no pair occurs at least twice.",
    ],
    pseudocode: `trainBpe(wordCounts, numMerges):
  words = each word as a list of characters, with its count
  merges = []
  repeat until numMerges merges:
    count every adjacent pair, weighted by word count
    best = pair with the highest count (first seen wins ties)
    if best count < 2: stop
    append best to merges
    replace best with its joined symbol in every word
  return merges`,
    code: ["bpe-types", "count-pairs", "merge-pair", "train-bpe"],
    functions: [
      { name: "countPairs", description: "Tallies adjacent pairs across all words, weighted by frequency, keeping first-seen order for tie-breaking." },
      { name: "mergePair", description: "Scans left to right and replaces non-overlapping occurrences of the pair with the joined symbol." },
      { name: "trainBpe", description: "Runs the count–pick–merge loop and returns the merges with the count each had when learned." },
    ],
    edgeCases: [
      "`aaa` with the merge a+a gives `aa`, `a`: occurrences never overlap.",
      "A corpus where no pair repeats learns nothing.",
      "Merges can create a symbol that already exists through a different pair; the vocabulary keeps one entry.",
    ],
    complexity: {
      time: "O(M × N) for M merges over N total symbols in the distinct words.",
      space: "O(N + P) for the words and P distinct pairs.",
      note: "Production trainers avoid recounting everything each round by updating only the pairs next to each merge and keeping counts in a priority queue.",
    },
    quiz: [
      {
        question: "On the Learn page corpus, why is `u` + `g` merged first?",
        options: ["It is alphabetically first", "It occurs 20 times, more than any other pair", "It is the longest pair", "It appears in the most distinct words"],
        answer: 1,
        explanation: "u+g appears in hug (×10), pug (×5) and hugs (×5): 20 in total, the highest count.",
      },
    ],
    exercise: {
      prompt: "Write `vocabularyAfterTraining`, taking word counts and a number of merges, that returns the base characters followed by one entry per merge.",
      hint: "Collect the distinct characters, sort them, then append each merge's joined symbol.",
      solution: "exercise-vocabulary-after-training",
    },
  },
  {
    id: "bpe-encoding",
    title: "BPE encoding",
    summary: "Apply merges by rank",
    objective: "Encode new words with learned merges, applying the earliest-learned merge first.",
    problem: "Given a word and the ordered merges, split it into characters and keep merging until no learned merge applies.",
    explanation: [
      "Encoding never counts anything. A merge's rank is its position in the learned list. At each step, find the adjacent pair with the lowest rank, merge it, and repeat. This is how OpenAI's educational tiktoken implementation encodes.",
      "Ranks are looked up in a table built once from the merge list, so each word only pays for its own length.",
      "A character that never appeared in training stays a lone symbol with no vocabulary entry. In character-based BPE it must become [UNK]; byte-level BPE, the next lesson, avoids this.",
    ],
    pseudocode: `buildRanks(merges): pair -> position in merges

encodeWord(word, ranks):
  symbols = characters of word
  loop:
    best = adjacent pair with the lowest rank (ignore pairs with no rank)
    if none: return symbols
    symbols = mergePair(symbols, best)`,
    code: ["encode-word"],
    functions: [
      { name: "buildRanks", description: "Pair → rank table, built once; if a pair repeats, its first rank wins." },
      { name: "encodeWord", description: "Repeatedly merges the lowest-rank pair present. The optional trace records every intermediate state." },
    ],
    edgeCases: [
      "`mug`: `m` was never seen, so it stays alone and would need [UNK].",
      "A single character, or a word with no learned pairs, is returned unchanged.",
      "The result depends on the order of merges, not on frequencies in the new text.",
    ],
    complexity: { time: "O(L²) per word of length L: up to L−1 merges, each scanning the word.", space: "O(L) for the symbols, plus O(M) for the rank table.", note: "Faster encoders keep candidate pairs in a heap and cache whole words, since common words repeat." },
    quiz: [
      {
        question: "With merges [u+g, u+n, h+ug], what does `hugs` become?",
        options: ["hugs", "hug + s", "h + ug + s", "hu + gs"],
        answer: 1,
        explanation: "u+g (rank 1) gives h·ug·s, then h+ug (rank 3) gives hug·s. No merge joins hug and s.",
      },
    ],
    exercise: {
      prompt: "Write `applyMergesInOrder`, taking a word and the merges: apply each merge once, in learned order.",
      hint: "Loop over the merges and call mergePair for each.",
      solution: "exercise-apply-merges-in-order",
    },
  },
  {
    id: "byte-level-bpe",
    title: "Byte-level BPE fundamentals",
    summary: "256 base symbols, no [UNK]",
    objective: "Run BPE on UTF-8 bytes so any text can be encoded, and see where token boundaries can fall.",
    problem: "Convert text to UTF-8 bytes, train and apply BPE over bytes, and decode IDs back to the exact text.",
    explanation: [
      "Byte-level BPE starts from the 256 possible byte values instead of characters. Every string is a sequence of UTF-8 bytes, so every input can be encoded and an unknown token is never needed. GPT-2 introduced this for large language models.",
      "Here each byte is stored as the one-character string `String.fromCharCode(byte)`, so the BPE code from the previous lessons works unchanged. GPT-2 uses a similar trick, mapping bytes to printable characters.",
      "A token is now a byte sequence, and it may hold only part of a character: é is two bytes and an emoji four. Decoding a partial character produces U+FFFD, the replacement character, which is why decoders must join all bytes before turning them into text.",
    ],
    pseudocode: `textToByteSymbols(text): one symbol per UTF-8 byte

train:
  split corpus into chunks (a space stays with the next word)
  count chunks as byte strings, then trainBpe on them
  vocabulary = all 256 bytes + one entry per merge

encode(text):  for each chunk: encodeWord(bytes of chunk, ranks) -> IDs
decode(ids):   tokens -> concatenated bytes -> TextDecoder`,
    code: ["byte-symbols", "byte-level-tokenizer"],
    functions: [
      { name: "textToByteSymbols", description: "TextEncoder gives UTF-8 bytes; each becomes a one-character symbol." },
      { name: "byteSymbolsToText", description: "Reassembles bytes and decodes them with TextDecoder, which writes U+FFFD for invalid sequences." },
      { name: "trainByteLevelTokenizer", description: "Pre-splits into chunks, trains BPE over bytes, and puts all 256 bytes in the vocabulary first." },
    ],
    edgeCases: [
      "Characters never seen in training still encode, as single-byte tokens.",
      "A token boundary can fall inside a multi-byte character.",
      "A lone UTF-16 surrogate is not valid Unicode: TextEncoder writes U+FFFD, so it cannot round-trip.",
    ],
    complexity: { time: "Same as BPE, but over bytes: up to 4 symbols per code point before merging.", space: "O(256 + M) vocabulary entries.", note: "Byte-level tokenizers accept longer sequences for scripts that are rare in training, in exchange for never needing [UNK]." },
    quiz: [
      {
        question: "Why does byte-level BPE never need an unknown token?",
        options: ["It has a huge vocabulary", "Every text is UTF-8 bytes, and all 256 bytes are in the vocabulary", "It lowercases text", "It skips unknown characters"],
        answer: 1,
        explanation: "Whatever the input, it is made of bytes, and each byte has a base token.",
      },
    ],
    exercise: {
      prompt: "Write `bytesPerCharacter`, which returns each code point of a text with its UTF-8 length.",
      hint: "Iterate with Array.from and encode each character with TextEncoder.",
      solution: "exercise-bytes-per-character",
    },
  },
  {
    id: "wordpiece",
    title: "WordPiece greedy longest-match",
    summary: "Longest match, ## continuations",
    objective: "Implement BERT-style WordPiece tokenization of a single word.",
    problem: "Split a word into vocabulary pieces by always taking the longest match from the current position.",
    explanation: [
      "WordPiece tokenization is greedy: from the current position, try the longest remaining substring; if it is not in the vocabulary, drop one character from the end and try again. Pieces after the first are looked up with a `##` prefix, meaning “continues the previous piece”.",
      "If no piece matches at some position, BERT's tokenizer returns the unknown token for the whole word, even if earlier pieces matched. Words longer than a limit (100 characters in BERT) are also unknown.",
      "WordPiece training (not shown) builds the vocabulary by merging pairs that most improve a likelihood score; tokenization uses only the finished vocabulary.",
    ],
    pseudocode: `wordPiece(word, vocabulary):
  if word is too long: return [UNK]
  start = 0
  while start < length:
    end = length
    while start < end:
      piece = word[start:end], with "##" if start > 0
      if piece in vocabulary: keep it, break
      end = end - 1
    if nothing matched: return [UNK]
    start = end`,
    code: ["wordpiece"],
    functions: [
      { name: "wordPiece", description: "The two nested loops: the outer one advances `start`, the inner one shrinks `end` until a vocabulary piece matches." },
    ],
    edgeCases: [
      "`naïve`: ï is not in the vocabulary, so the whole word becomes [UNK].",
      "A word that is a vocabulary entry stays one token.",
      "`##s` and `s` are different entries: the prefix marks position, not meaning.",
    ],
    complexity: { time: "O(L²) lookups per word in the worst case, each building a substring of up to L characters.", space: "O(L).", note: "Fast WordPiece implementations use a trie so each word is scanned in linear time." },
    quiz: [
      {
        question: "Why is `unaffable` split as `un`, `##aff`, `##able` and not `una`, …?",
        options: ["Alphabetical order", "From each position, the longest vocabulary match is taken; `una` is not in the vocabulary", "Shorter pieces are preferred", "It is random"],
        answer: 1,
        explanation: "The longest prefix in the vocabulary is `un`; from there the longest `##` match is `##aff`, then `##able`.",
      },
    ],
    exercise: {
      prompt: "Write `wordPieceIds`, taking a word and a vocabulary, that returns IDs instead of pieces.",
      hint: "Call wordPiece, then look up each piece; fall back to the unknown token's ID.",
      solution: "exercise-wordpiece-ids",
    },
  },
  {
    id: "unigram",
    title: "Unigram segmentation",
    summary: "Best path by Viterbi",
    objective: "Find the highest-scoring segmentation with dynamic programming, and compare it with greedy matching and brute force.",
    problem: "Given pieces with log probabilities, split a word into pieces so that the sum of their scores is as high as possible.",
    explanation: [
      "A Unigram model gives every piece a probability. The probability of a segmentation is the product of its pieces' probabilities, so with log probabilities it is the sum. The best segmentation has the highest sum.",
      "Trying every segmentation is exponential: a word of n characters has up to 2ⁿ⁻¹ splits. The Viterbi algorithm avoids this. `best[i]` is the highest score for the first i characters; it only depends on `best[start]` plus the score of the piece from `start` to `i`. Remembering where the last piece started lets us walk back and recover the pieces.",
      "The scores here are hand-assigned for teaching. With them, Viterbi chooses `trans` + `former` (−12.5) while greedy longest-match takes `transform` + `er` (−13). SentencePiece also handles characters with no piece by giving them an unknown token with a penalty; here such input returns null.",
    ],
    pseudocode: `viterbi(text, scores):
  best[0] = 0; best[1..n] = -infinity
  for end = 1..n:
    for start in the last maxPieceLength positions:
      piece = text[start:end]
      if piece has a score and best[start] + score > best[end]:
        best[end] = best[start] + score; from[end] = start
  if best[n] is unreachable: return null
  walk back from n using from[] to collect the pieces`,
    code: ["viterbi", "all-segmentations"],
    functions: [
      { name: "viterbi", description: "Fills best[] and from[] left to right, then reconstructs the winning pieces from the end." },
      { name: "allSegmentations", description: "Brute-force recursion over every split, used to check Viterbi on short words." },
    ],
    edgeCases: [
      "A character with no piece makes the word unsegmentable: null.",
      "Equal scores: the first split found is kept.",
      "Empty string: zero pieces with score 0.",
    ],
    complexity: { time: "O(n × K) candidate pieces for n characters and maximum piece length K (each substring costs up to K more).", space: "O(n).", note: "Brute force is O(2ⁿ). Viterbi makes Unigram practical; real tokenizers also use a trie of pieces." },
    quiz: [
      {
        question: "Why can Unigram's answer differ from greedy longest-match?",
        options: ["It uses a different vocabulary", "It compares whole segmentations by total score instead of committing to the longest first piece", "It is random", "It lowercases text"],
        answer: 1,
        explanation: "A long first piece can force poor pieces later. Viterbi considers every path and picks the best total.",
      },
    ],
    exercise: {
      prompt: "Write `greedySegment` (longest match first, over the Unigram pieces) and compare its score with Viterbi's.",
      hint: "Shrink `end` from the right until the substring has a score, like WordPiece without ##.",
      solution: "exercise-greedy-segment",
    },
  },
  {
    id: "special-tokens",
    title: "Special-token handling",
    summary: "Specials, BOS/EOS, padding",
    objective: "Keep special tokens intact, frame sequences with BOS/EOS, and pad batches with an attention mask.",
    problem: "Split text so special tokens are recognised whole, add sequence markers, and make sequences in a batch the same length.",
    explanation: [
      "Special tokens such as `<|endoftext|>` mark structure, not text. They must be matched before normal tokenization; otherwise `<|endoftext|>` would be split into ordinary pieces like `<`, `|`, `end`.",
      "Whether user text may produce special tokens is a security decision. OpenAI's tiktoken, for example, raises an error by default if the input contains a special token's text, so users cannot inject control tokens. This lesson's splitter recognises them; a production system should decide explicitly.",
      "Many models wrap each sequence with beginning and end markers (BOS and EOS). To process sequences of different lengths together, shorter ones are padded with a PAD ID, and an attention mask (1 for real tokens, 0 for padding) tells the model to ignore the padding. Which specials exist and where they go depends on the model.",
    ],
    pseudocode: `splitOnSpecialTokens(text, specials):
  sort specials longest first
  scan text; at each position, if a special starts here:
    emit the plain text before it, then the special
  emit any remaining plain text

padBatch(sequences, padId):
  length = longest sequence
  ids  = each sequence + padId repeated to length
  mask = 1 per real token + 0 per padding`,
    code: ["split-special-tokens", "add-special-tokens"],
    functions: [
      { name: "splitOnSpecialTokens", description: "Returns plain and special parts in order; longer specials are tried first." },
      { name: "addBosEos", description: "Puts BOS before and EOS after the IDs." },
      { name: "padBatch", description: "Right-pads to the longest sequence and builds the matching attention mask." },
    ],
    edgeCases: [
      "Adjacent specials: two special parts, no empty plain parts.",
      "Text with no specials: one plain part.",
      "Empty batch: length 0, no rows.",
    ],
    complexity: { time: "O(n × S) to split n characters with S specials (each check compares up to the special's length).", space: "O(n).", note: "Real tokenizers compile specials into one regular expression or trie." },
    quiz: [
      {
        question: "What does an attention mask of 0 mean?",
        options: ["An unknown token", "A padding position the model should ignore", "The end of the sequence", "A special token"],
        answer: 1,
        explanation: "Padding only makes sequences the same length; the mask stops it from affecting the result.",
      },
    ],
    exercise: {
      prompt: "Write `stripSpecialIds`, taking IDs and the special IDs, to remove special tokens before showing decoded text.",
      hint: "Filter out any ID contained in specialIds.",
      solution: "exercise-strip-special-ids",
    },
  },
  {
    id: "testing",
    title: "Unit testing and edge cases",
    summary: "Round trips and tricky input",
    objective: "Test tokenizers with round-trip checks and a deliberate set of edge cases.",
    problem: "Write a reusable round-trip check and run it against every tokenizer in this course with difficult inputs.",
    explanation: [
      "The most valuable tokenizer test is the round trip: `decode(encode(text)) === text`. Byte-level BPE should pass for any valid Unicode text; word-level fails by design because it lowercases and drops spacing.",
      "Edge cases to include in every tokenizer test suite: the empty string, whitespace only, tabs and newlines, combining marks (`e` + U+0301), emoji with modifiers, scripts not in the training data, very long words and text containing special-token strings.",
      "Some inputs are not valid text at all. A lone UTF-16 surrogate cannot be encoded as UTF-8, so TextEncoder writes U+FFFD and even a perfect byte-level tokenizer cannot round-trip it. Tests should state that as expected behaviour rather than hide it. This project runs these tests with Vitest on every push.",
    ],
    pseudocode: `roundTrips(tokenizer, text):
  return tokenizer.decode(tokenizer.encode(text)) == text

for each tokenizer, for each edge case:
  expect roundTrips to match the tokenizer's documented behaviour`,
    code: ["round-trip"],
    functions: [
      { name: "roundTrips", description: "The core property test, usable with any Tokenizer." },
      { name: "hasLoneSurrogate", description: "Detects invalid UTF-16 so tests can expect U+FFFD instead of failing mysteriously." },
    ],
    edgeCases: [
      "Empty and whitespace-only strings.",
      "Control characters: tabs, newlines, carriage returns.",
      "Lone surrogates: not valid Unicode; expect replacement characters.",
    ],
    complexity: { time: "O(n) per round trip plus the tokenizer's own cost.", space: "O(n).", note: "Property-based testing generates many random strings automatically; the same round-trip check works unchanged." },
    quiz: [
      {
        question: "Why does byte-level BPE fail to round-trip `\"x\\uD800y\"`?",
        options: ["The merges are wrong", "A lone surrogate is not valid Unicode, so UTF-8 encoding replaces it with U+FFFD", "It needs [UNK]", "The string is too long"],
        answer: 1,
        explanation: "The information is lost before tokenization even starts, when the string is converted to UTF-8.",
      },
    ],
    exercise: {
      prompt: "Write `firstMismatch`, taking the expected and actual strings and returning the first code-point index where two strings differ, or −1.",
      hint: "Compare Array.from of both strings position by position, up to the longer length.",
      solution: "exercise-first-mismatch",
    },
  },
];
