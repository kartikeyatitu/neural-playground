import type { NormalizationId, PreTokenizationId } from "./types";

/**
 * Normalization: clean-up applied to the whole text before splitting.
 * - none: GPT-2-style byte-level BPE keeps the text exactly as written.
 * - lowercase: an "uncased" tokenizer; BERT uncased additionally strips accents (not done here).
 * - nfkc-collapse: Unicode NFKC plus whitespace collapsing, similar to SentencePiece's default.
 */
export function normalize(text: string, normalization: NormalizationId): string {
  switch (normalization) {
    case "none":
      return text;
    case "lowercase":
      return text.toLowerCase();
    case "nfkc-collapse":
      return text.normalize("NFKC").replace(/\s+/g, " ").trim();
  }
}

/**
 * GPT-2's split pattern, with \p{M} added to the letter classes so that combining marks
 * (such as Devanagari vowel signs) stay with their letters, as newer OpenAI patterns do.
 * Built with the RegExp constructor because \p{…} escapes need an ES2018 regex engine.
 */
const GPT2_PATTERN = new RegExp(
  "'(?:[sdmt]|ll|ve|re)| ?[\\p{L}\\p{M}]+| ?\\p{N}+| ?[^\\s\\p{L}\\p{M}\\p{N}]+|\\s+(?!\\S)|\\s+",
  "gu",
);

/** BERT-style: split on whitespace, and make each punctuation character its own chunk. */
const PUNCTUATION = "\\p{P}!-/:-@\\[-`{-~";
const WHITESPACE_PUNCTUATION_PATTERN = new RegExp(`[^\\s${PUNCTUATION}]+|[${PUNCTUATION}]`, "gu");

export const METASPACE = "▁";

/**
 * Pre-tokenization: splits the normalized text into chunks. The algorithm then runs on each
 * chunk separately, so a token never crosses a chunk boundary.
 */
export function preTokenize(text: string, preTokenization: PreTokenizationId): string[] {
  switch (preTokenization) {
    case "gpt2-regex":
      return text.match(GPT2_PATTERN) ?? [];
    case "whitespace-punctuation":
      return text.match(WHITESPACE_PUNCTUATION_PATTERN) ?? [];
    case "metaspace": {
      if (text.length === 0) return [];
      // Spaces become ▁ and a ▁ is added at the start, so every word starts with ▁.
      const marked = METASPACE + text.replace(/ /g, METASPACE);
      return marked.split(new RegExp(`(?=${METASPACE})`, "u")).filter((chunk) => chunk.length > 0);
    }
    case "none":
      return text.length === 0 ? [] : [text];
  }
}

export type TextClass = "whitespace" | "punctuation" | "number" | "word";

const NUMBER_PATTERN = new RegExp("^[\\s▁]?\\p{N}+$", "u");
const WORDLIKE_PATTERN = new RegExp("[\\p{L}\\p{M}\\p{N}]", "u");

/** Rough class of a piece of text, used to label tokens. */
export function classifyText(text: string): TextClass {
  const trimmed = text.replace(/^##/, "");
  if (/^[\s▁]+$/u.test(trimmed)) return "whitespace";
  if (NUMBER_PATTERN.test(trimmed)) return "number";
  if (!WORDLIKE_PATTERN.test(trimmed)) return "punctuation";
  return "word";
}

/** A lookup object with no prototype, so keys like "constructor" or "__proto__" are plain keys. */
export function createLookup<T>(): Record<string, T> {
  return Object.create(null) as Record<string, T>;
}

export function lookup<T>(table: Readonly<Record<string, T>>, key: string): T | undefined {
  return Object.prototype.hasOwnProperty.call(table, key) ? table[key] : undefined;
}
