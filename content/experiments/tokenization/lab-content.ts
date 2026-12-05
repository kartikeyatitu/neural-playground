/**
 * Explanations shown in the Tokenization Visual Lab: the pipeline stages and the
 * algorithms. Real-world tokenizers are named only where the behaviour described is
 * documented (Hugging Face Tokenizers, SentencePiece, OpenAI's tiktoken).
 */

import type { AlgorithmId, NormalizationId, PreTokenizationId } from "../../../lib/tokenization/types";

export type PipelineStageId = "raw" | "normalization" | "pre-tokenization" | "model" | "tokens" | "ids";

export interface PipelineStageInfo {
  id: PipelineStageId;
  title: string;
  /** One-line summary shown on the stage button. */
  short: string;
  what: string;
  why: string;
  effect: string;
  /** How real tokenizers differ at this stage. */
  variations: readonly string[];
}

export const PIPELINE_STAGES: readonly PipelineStageInfo[] = [
  {
    id: "raw",
    title: "Raw text",
    short: "Exactly what was typed",
    what: "The input string, before any processing. Computers store it as Unicode characters, encoded as bytes.",
    why: "Everything later is derived from it, and a good tokenizer can turn tokens back into this exact text.",
    effect: "Invisible details matter here: a double space, a newline or an emoji modifier all reach the tokenizer.",
    variations: [
      "Tokenizers receive the same raw text, but they disagree on what to keep from it in the next two stages.",
    ],
  },
  {
    id: "normalization",
    title: "Normalization",
    short: "Clean up and standardise",
    what: "Rewrites the text into a standard form: for example lowercasing, Unicode normalization or collapsing spaces.",
    why: "Text that looks the same can be stored differently (é can be one code point or two). Normalizing first means it gets the same tokens.",
    effect: "Whatever normalization removes, such as capital letters, the model can never see.",
    variations: [
      "GPT-2 (byte-level BPE): no normalization. Text is kept exactly as written.",
      "BERT uncased (WordPiece): lowercases, strips accents and removes control characters.",
      "SentencePiece models such as T5 (Unigram): NFKC-based normalization by default.",
    ],
  },
  {
    id: "pre-tokenization",
    title: "Pre-tokenization",
    short: "Split into chunks",
    what: "Splits the text into chunks, usually words, numbers and punctuation. The algorithm then works inside each chunk.",
    why: "It keeps tokens from crossing word boundaries and makes the algorithm much faster.",
    effect: "Decides whether a space belongs to the following word (GPT-2), is dropped (BERT) or becomes ▁ (SentencePiece).",
    variations: [
      "GPT-2 and later OpenAI tokenizers: a regular expression separates words, numbers and punctuation; a leading space stays attached to the next word.",
      "BERT: splits on whitespace and makes every punctuation character its own chunk.",
      "SentencePiece: does not pre-split. It treats spaces as the ordinary symbol ▁, so the original text can be restored exactly.",
    ],
  },
  {
    id: "model",
    title: "Tokenization algorithm",
    short: "Split chunks into tokens",
    what: "The algorithm splits each chunk into vocabulary entries: by applying merges (BPE), longest matches (WordPiece) or the best-scoring split (Unigram).",
    why: "No vocabulary can list every word, so the algorithm decides how to build unfamiliar words from known pieces.",
    effect: "The same chunk can produce different tokens under different algorithms, even with similar vocabularies.",
    variations: [
      "BPE: GPT-2, GPT-4 and Llama 3 (all byte-level).",
      "WordPiece: BERT and DistilBERT.",
      "Unigram: T5 and ALBERT, through the SentencePiece library.",
    ],
  },
  {
    id: "tokens",
    title: "Tokens",
    short: "The final pieces",
    what: "The list of vocabulary entries that represents the text.",
    why: "This is the unit the model reads: its context window and its cost are both counted in tokens.",
    effect: "Fewer tokens for the same text means the model can read more of it at once.",
    variations: [
      "Many tokenizers then add special tokens: BERT wraps the input in [CLS] … [SEP] and Llama adds <s> at the start. This lab skips that step.",
    ],
  },
  {
    id: "ids",
    title: "Token IDs",
    short: "Look up each token's number",
    what: "Each token is replaced by its position in the vocabulary. The model receives only these integers.",
    why: "Neural networks work with numbers; each ID selects one row of the model's embedding table.",
    effect: "IDs only mean something for one vocabulary: the same word has different IDs in GPT-2 and BERT.",
    variations: ["The IDs in this lab come from its own small vocabularies, so they will not match any real model."],
  },
];

export interface AlgorithmInfo {
  id: AlgorithmId;
  label: string;
  tagline: string;
  how: string;
  usedBy: string;
  /** Where the lab's version is simpler than production tokenizers. */
  simplifications: readonly string[];
}

export const ALGORITHMS: readonly AlgorithmInfo[] = [
  {
    id: "bpe",
    label: "BPE",
    tagline: "Merge frequent pairs",
    how: "Starts from single characters (or bytes) and applies merge rules in the order they were learned. Training learns a merge by repeatedly joining the most frequent adjacent pair.",
    usedBy: "GPT-2, GPT-4 and Llama 3 use byte-level BPE.",
    simplifications: [
      "Merges are learned in your browser from a 17-line training text, so many words are only partly merged.",
      "Splits text with a GPT-2-style pattern that also keeps combining marks with their letters.",
      "Character mode uses <unk> for characters missing from the training text; byte-level mode never needs it.",
    ],
  },
  {
    id: "wordpiece",
    label: "WordPiece",
    tagline: "Greedy longest match",
    how: "At each position, takes the longest piece that exists in the vocabulary. Pieces after the first start with ##. If no piece matches, the whole word becomes [UNK].",
    usedBy: "BERT and DistilBERT.",
    simplifications: [
      "A hand-written vocabulary of about 190 lowercase ASCII entries, so non-Latin words become [UNK].",
      "Lowercases text, but does not strip accents as BERT uncased does.",
      "Training is not shown: it picks merges by a score that favours pairs whose parts are rare on their own.",
    ],
  },
  {
    id: "unigram",
    label: "Unigram",
    tagline: "Best-scoring split",
    how: "Considers every way to split a word into vocabulary pieces. Each piece has a log probability; the split with the highest total wins (found with the Viterbi algorithm).",
    usedBy: "T5 and ALBERT, through SentencePiece.",
    simplifications: [
      "Scores are hand-assigned for teaching, not learned from data.",
      "Runs on each ▁-separated word rather than the whole sentence at once.",
    ],
  },
  {
    id: "word",
    label: "Word-level",
    tagline: "Whole words only",
    how: "Looks up each whole word in a fixed list. Any word not in the list becomes [UNK], and its meaning is lost.",
    usedBy: "Early NLP systems and word-embedding models such as word2vec.",
    simplifications: ["A vocabulary of about 90 words; real word-level vocabularies had tens or hundreds of thousands."],
  },
  {
    id: "character",
    label: "Character-level",
    tagline: "One character each",
    how: "Every Unicode character (code point) is its own token. The vocabulary is tiny, but sequences become very long.",
    usedBy: "Some research models, such as CANINE, read characters directly.",
    simplifications: ["The vocabulary covers ASCII and the Devanagari block; anything else, such as emoji, becomes [UNK]."],
  },
];

export const LIBRARY_NOTES: readonly string[] = [
  "Byte-level BPE is a mode of BPE, not a separate algorithm: it starts from the 256 byte values instead of characters.",
  "SentencePiece is a tokenizer library, not an algorithm. It implements both BPE and Unigram.",
];

export const NORMALIZATION_LABELS: Readonly<Record<NormalizationId, string>> = {
  none: "None: the text is kept exactly as written (GPT-2 style).",
  lowercase: "Lowercase (BERT-uncased style, without its accent stripping).",
  "nfkc-collapse": "Unicode NFKC, then runs of whitespace collapsed to one space (SentencePiece style).",
};

export const PRE_TOKENIZATION_LABELS: Readonly<Record<PreTokenizationId, string>> = {
  "gpt2-regex": "GPT-2-style pattern: words, numbers and punctuation; a space stays with the next word.",
  "whitespace-punctuation": "Split on whitespace; each punctuation mark becomes its own chunk (BERT style).",
  metaspace: "Spaces become ▁ and each word starts a new chunk (SentencePiece style).",
  none: "None: the whole text is one chunk.",
};
