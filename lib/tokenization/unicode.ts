/**
 * Unicode helpers. JavaScript strings are UTF-16, so `text.length` counts UTF-16 code units:
 * "😀".length is 2 and "नमस्ते".length is 6. These helpers count what learners actually mean:
 * - code points: Array.from / for…of iterate by code point
 * - grapheme clusters (user-perceived characters): Intl.Segmenter
 * - UTF-8 bytes: TextEncoder
 */

const encoder = new TextEncoder();

export function codePointsOf(text: string): string[] {
  return Array.from(text);
}

export function utf8BytesOf(text: string): number[] {
  return Array.from(encoder.encode(text));
}

export function formatCodePoint(char: string): string {
  const value = char.codePointAt(0) ?? 0;
  return `U+${value.toString(16).toUpperCase().padStart(4, "0")}`;
}

export function formatByte(byte: number): string {
  return byte.toString(16).toUpperCase().padStart(2, "0");
}

export type ByteRole = "ascii" | "lead" | "continuation";

/** In UTF-8, 0xxxxxxx is a whole ASCII character, 10xxxxxx continues a character, 11xxxxxx starts one. */
export function byteRole(byte: number): ByteRole {
  if (byte < 0x80) return "ascii";
  if (byte < 0xc0) return "continuation";
  return "lead";
}

/** Splits text into user-perceived characters. Falls back to code points without Intl.Segmenter. */
export function graphemesOf(text: string): string[] {
  if (typeof Intl !== "undefined" && "Segmenter" in Intl) {
    const segmenter = new Intl.Segmenter(undefined, { granularity: "grapheme" });
    return Array.from(segmenter.segment(text), (part) => part.segment);
  }
  return codePointsOf(text);
}

/** Counts words with Intl.Segmenter (works for scripts without spaces too). */
export function countWords(text: string): number {
  if (typeof Intl !== "undefined" && "Segmenter" in Intl) {
    const segmenter = new Intl.Segmenter(undefined, { granularity: "word" });
    let count = 0;
    for (const part of segmenter.segment(text)) {
      if (part.isWordLike) count += 1;
    }
    return count;
  }
  return text.split(/\s+/).filter((word) => word.length > 0).length;
}

export interface CodePointInfo {
  char: string;
  codePoint: string;
  utf16Units: number;
  bytes: number[];
}

export interface GraphemeInfo {
  text: string;
  codePoints: CodePointInfo[];
  /** Offset of the grapheme's first byte in the UTF-8 encoding of the whole text. */
  byteStart: number;
}

export interface TextStats {
  utf16Units: number;
  codePoints: number;
  graphemes: number;
  utf8Bytes: number;
  words: number;
}

export function textStats(text: string): TextStats {
  return {
    utf16Units: text.length,
    codePoints: codePointsOf(text).length,
    graphemes: graphemesOf(text).length,
    utf8Bytes: encoder.encode(text).length,
    words: countWords(text),
  };
}

/** Grapheme → code points → UTF-8 bytes, for the character and byte explorer. */
export function analyzeGraphemes(text: string): GraphemeInfo[] {
  let byteStart = 0;
  return graphemesOf(text).map((grapheme) => {
    const codePoints = codePointsOf(grapheme).map((char) => ({
      char,
      codePoint: formatCodePoint(char),
      utf16Units: char.length,
      bytes: utf8BytesOf(char),
    }));
    const info = { text: grapheme, codePoints, byteStart };
    byteStart += codePoints.reduce((sum, point) => sum + point.bytes.length, 0);
    return info;
  });
}

/** Makes whitespace visible: space → ␣, newline → ↵, tab → ⇥. */
export function showWhitespace(text: string): string {
  return text.replace(/ /g, "␣").replace(/\n/g, "↵").replace(/\t/g, "⇥");
}

/** What a screen reader should say for a token, e.g. " cat" → "space cat". */
export function spokenText(text: string): string {
  return text
    .replace(/ /g, " space ")
    .replace(/\n/g, " newline ")
    .replace(/\t/g, " tab ")
    .replace(/▁/g, " word boundary ")
    .replace(/\s+/g, " ")
    .trim();
}

export interface UnicodeObservation {
  id: "lone-surrogate" | "not-nfc" | "combining-mark" | "zero-width-joiner" | "emoji-modifier" | "astral";
  message: string;
}

const COMBINING_MARK = new RegExp("\\p{M}", "u");

/** Facts about the text that explain surprising counts or tokens, computed from its code points. */
export function unicodeObservations(text: string): UnicodeObservation[] {
  const codes = codePointsOf(text).map((char) => char.codePointAt(0) ?? 0);
  const has = (test: (code: number) => boolean) => codes.some(test);
  const observations: UnicodeObservation[] = [];

  if (has((code) => code >= 0xd800 && code <= 0xdfff)) {
    observations.push({
      id: "lone-surrogate",
      message: "Contains an unpaired UTF-16 surrogate. It is not valid Unicode, so TextEncoder writes U+FFFD (bytes EF BF BD) instead, and the original cannot be recovered.",
    });
  }
  if (text.normalize("NFC") !== text) {
    observations.push({
      id: "not-nfc",
      message: `Not in NFC form: Unicode normalization would change it from ${codes.length} to ${codePointsOf(text.normalize("NFC")).length} code points. Look-alike text can tokenize differently unless the tokenizer normalizes first.`,
    });
  }
  if (codePointsOf(text).some((char) => COMBINING_MARK.test(char))) {
    observations.push({
      id: "combining-mark",
      message: "Contains combining marks (accents, Devanagari vowel signs): code points that attach to the character before them.",
    });
  }
  if (has((code) => code === 0x200d)) {
    observations.push({
      id: "zero-width-joiner",
      message: "Contains a zero-width joiner (U+200D), which glues several emoji into one visible character.",
    });
  }
  if (has((code) => (code >= 0x1f3fb && code <= 0x1f3ff) || code === 0xfe0f)) {
    observations.push({
      id: "emoji-modifier",
      message: "Contains an emoji modifier or variation selector: an extra code point that changes how the emoji before it looks.",
    });
  }
  if (has((code) => code > 0xffff)) {
    observations.push({
      id: "astral",
      message: "Contains characters beyond U+FFFF (most emoji): each is 2 UTF-16 units in JavaScript and 4 bytes in UTF-8.",
    });
  }
  return observations;
}
