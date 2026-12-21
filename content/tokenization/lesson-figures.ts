/**
 * The Module 01 lesson figures, computed by lib/tokenization from the lab's small educational
 * vocabularies (the same ones the Experiment uses). Nothing here is typed in by hand except the
 * input texts and the toy corpus, so the figures cannot drift from the algorithms.
 */
import { BPE_TRAINING_TEXT } from "../experiments/tokenization/vocabularies";
import { bpeTokens, bpeTrainingSteps, encodeBpe, trainBpe, type BpeTrainingWord } from "../../lib/tokenization/bpe";
import { tokenize, vocabularyFor } from "../../lib/tokenization/lab";
import { preTokenize } from "../../lib/tokenization/text-processing";
import { byteRole, codePointsOf, formatByte, formatCodePoint, utf8BytesOf } from "../../lib/tokenization/unicode";
import { segmentWordPiece } from "../../lib/tokenization/wordpiece";
import type { AlgorithmId, BpeMode, Token } from "../../lib/tokenization/types";
import type { BpeFigureStep, FigureToken, TokenizationFigure } from "./figure-types";

const LAB_NOTE = "Computed by this course's small educational tokenizers (the same ones as the Experiment). The IDs are positions in those toy vocabularies, not GPT, Claude or Llama token IDs.";

const toFigureToken = (token: Token): FigureToken => ({
  text: token.display,
  id: token.id,
  ...(token.kind === "unknown" ? { unknown: true } : {}),
});

// ── Character vs word vs subword ────────────────────────────────────────────────

const GRANULARITY_TEXT = "Tokenizers split unhappiness.";
const GRANULARITY_RUNS: readonly { algorithm: AlgorithmId; mode: BpeMode; label: string; note: string }[] = [
  { algorithm: "character", mode: "character", label: "Character", note: "Every character is a token: nothing is unknown, but the sequence is long and each token carries little meaning." },
  { algorithm: "word", mode: "character", label: "Word", note: "Few tokens, but words missing from the vocabulary collapse into [UNK] and their content is lost." },
  { algorithm: "bpe", mode: "character", label: "Subword (BPE)", note: "Frequent words and pieces stay whole; a word never seen in training is spelled from smaller pieces instead of being lost." },
  { algorithm: "wordpiece", mode: "character", label: "Subword (WordPiece)", note: "Pieces after the first carry ##, marking that they continue a word." },
];

export const FIG_GRANULARITY: TokenizationFigure = {
  kind: "granularity",
  caption: "The same sentence at three granularities",
  text: GRANULARITY_TEXT,
  variants: GRANULARITY_RUNS.map(({ algorithm, mode, label, note }) => {
    const result = tokenize(GRANULARITY_TEXT, algorithm, mode);
    return { label, note, tokens: result.tokens.map(toFigureToken), vocabularySize: result.vocabulary.entries.length };
  }),
  note: `${LAB_NOTE} Real vocabularies are far larger, so real subword tokenizers keep many more words whole.`,
};

// ── BPE training, step by step ──────────────────────────────────────────────────

/** The lesson's worked example (Hugging Face's classic toy corpus). */
export const BPE_TOY_CORPUS: readonly BpeTrainingWord[] = [
  { word: "hug", count: 10 },
  { word: "pug", count: 5 },
  { word: "pun", count: 12 },
  { word: "bun", count: 4 },
  { word: "hugs", count: 5 },
];

const PAIRS_SHOWN = 6;

function bpeFigureSteps(): BpeFigureStep[] {
  const steps = bpeTrainingSteps(BPE_TOY_CORPUS, 5);
  return steps.map((step, index) => {
    const merge = step.merge;
    const fresh = merge?.result;
    const previous = steps[index - 1]?.vocabulary.length ?? step.vocabulary.length;
    const chosenCount = merge ? (step.pairs[0]?.count ?? 0) : 0;
    return {
      label: merge ? `Merge ${index}: \`${merge.left}\` + \`${merge.right}\` → \`${merge.result}\` (count ${chosenCount})` : `Start: ${step.vocabulary.length} single characters`,
      note: merge
        ? `\`${merge.left}${merge.right}\` was the most frequent adjacent pair (${chosenCount}, counting each word as often as it occurs). Every occurrence is merged, and the new symbol joins the vocabulary.`
        : "Every word starts as single characters. The counts on the right are how often each adjacent pair occurs, weighted by word frequency: `u` + `g` occurs in hug (×10), pug (×5) and hugs (×5), so 20.",
      pairs: step.pairs.slice(0, PAIRS_SHOWN).map((p, i) => ({ left: p.left, right: p.right, count: p.count, chosen: merge !== null && i === 0 })),
      words: step.words.map((w) => ({ count: w.count, symbols: w.symbols.map((s, i) => ({ text: s, ...(w.mergedAt.includes(i) ? { fresh: true } : {}) })) })),
      vocabulary: step.vocabulary.map((piece, i) => ({ text: piece, ...(merge && i >= previous && piece === fresh ? { fresh: true } : {}) })),
    };
  });
}

export const FIG_BPE_TRAINING: TokenizationFigure = {
  kind: "bpeTraining",
  caption: "BPE training: count pairs, merge the most frequent, repeat",
  steps: bpeFigureSteps(),
  note: "Computed by `bpeTrainingSteps` (lib/tokenization/bpe.ts), which follows the same rule as the lab's trainer: ties go to the alphabetically first pair. Training stops at a target vocabulary size; here, after five merges.",
};

// ── Vocabulary size versus sequence length ──────────────────────────────────────

const VOCABULARY_TEXT = "The transformer reads the tokens.";
const MERGE_BUDGETS = [0, 10, 25, 50, 200] as const;

export const FIG_VOCABULARY_SIZE: TokenizationFigure = {
  kind: "vocabularySize",
  caption: "More merges, bigger vocabulary, shorter sequences",
  text: VOCABULARY_TEXT,
  points: MERGE_BUDGETS.map((budget) => {
    const model = trainBpe(BPE_TRAINING_TEXT, { mode: "character", maxMerges: budget });
    const tokens = bpeTokens(encodeBpe(preTokenize(VOCABULARY_TEXT, "gpt2-regex"), model), model);
    return { merges: model.merges.length, vocabularySize: model.vocabulary.entries.length, tokens: tokens.map(toFigureToken) };
  }),
  note: "Character-level BPE trained on the lab's few-sentence corpus with a growing merge budget. The corpus runs out of repeated pairs after about a hundred merges, which is why the last two settings differ so little. This sentence uses words from the training text; unfamiliar text would shrink less.",
};

// ── Unicode characters versus UTF-8 bytes ───────────────────────────────────────

const BYTES_TEXT = "café 🙂";

export const FIG_BYTES: TokenizationFigure = {
  kind: "bytes",
  caption: "Characters are not bytes: UTF-8 uses 1 to 4 bytes per character",
  text: BYTES_TEXT,
  characters: codePointsOf(BYTES_TEXT).map((char) => ({
    char,
    codePoint: formatCodePoint(char),
    bytes: utf8BytesOf(char).map((byte) => ({ hex: formatByte(byte), role: byteRole(byte) })),
  })),
  note: "Byte-level BPE starts from these 256 possible byte values instead of characters, so any text can be encoded without an unknown token; merges then rebuild common characters and words from bytes.",
};

// ── WordPiece longest match first ───────────────────────────────────────────────

const WORDPIECE_WORD = "tokenizers";

function wordPieceAttempts() {
  const segmentation = segmentWordPiece(WORDPIECE_WORD, vocabularyFor("wordpiece", "character"));
  const pieces: string[] = [];
  return segmentation.attempts.map((attempt) => {
    if (attempt.found) pieces.push(attempt.candidate);
    return { ...attempt, pieces: [...pieces] };
  });
}

export const FIG_WORDPIECE: TokenizationFigure = {
  kind: "wordpiece",
  caption: "WordPiece encoding: take the longest piece in the vocabulary, then continue",
  word: WORDPIECE_WORD,
  attempts: wordPieceAttempts(),
  note: "Greedy longest match first, as in BERT. Pieces after the first are looked up with the ## prefix. The vocabulary is this course's small BERT-style list, not BERT's.",
};

// ── Special tokens, padding and the attention mask ──────────────────────────────

const PADDING_TEXTS = ["tokens are pieces", "the tokens"] as const;

function paddingRows() {
  const vocabulary = vocabularyFor("wordpiece", "character");
  const special = (piece: string): FigureToken => ({ text: piece, id: vocabulary.ids[piece] ?? -1, special: true });
  const encoded = PADDING_TEXTS.map((text) => [special("[CLS]"), ...tokenize(text, "wordpiece").tokens.map(toFigureToken), special("[SEP]")]);
  const length = Math.max(...encoded.map((row) => row.length));
  return encoded.map((tokens, i) => {
    const padding = Array.from({ length: length - tokens.length }, () => special("[PAD]"));
    return { text: PADDING_TEXTS[i] ?? "", tokens: [...tokens, ...padding], mask: [...tokens.map(() => 1 as const), ...padding.map(() => 0 as const)] };
  });
}

export const FIG_PADDING: TokenizationFigure = {
  kind: "padding",
  caption: "A batch of two: special tokens, padding and the attention mask",
  rows: paddingRows(),
  note: `BERT-style framing: [CLS] at the start, [SEP] at the end, [PAD] to make both rows the same length. The mask is 1 for real tokens and 0 for padding, so attention ignores the padding (Module 04 shows how). ${LAB_NOTE}`,
};
