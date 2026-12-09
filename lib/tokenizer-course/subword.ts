/**
 * Implementation Lab, lessons 9–12: WordPiece, Unigram (Viterbi), special tokens and testing.
 * Regions between `// #region` and `// #endregion` are shown on the Implement page.
 */
import { lookupId, type Tokenizer, type Vocabulary } from "./basics";

// #region wordpiece
/**
 * Greedy longest-match-first (BERT's WordPiece). Pieces after the first carry "##".
 * If any position has no match, the whole word becomes the unknown token.
 */
export function wordPiece(word: string, vocabulary: Vocabulary, unknownToken = "[UNK]", maxChars = 100): string[] {
  const chars = Array.from(word);
  if (chars.length > maxChars) return [unknownToken];

  const pieces: string[] = [];
  let start = 0;
  while (start < chars.length) {
    let end = chars.length;
    let match: string | undefined;
    while (start < end) {
      const piece = (start > 0 ? "##" : "") + chars.slice(start, end).join("");
      if (lookupId(vocabulary, piece) !== undefined) {
        match = piece;
        break;
      }
      end -= 1; // shorten from the right and try again
    }
    if (match === undefined) return [unknownToken];
    pieces.push(match);
    start = end;
  }
  return pieces;
}
// #endregion

// #region viterbi
export interface Segmentation {
  pieces: string[];
  /** Sum of the pieces' log probabilities (higher is better). */
  score: number;
}

const round = (value: number) => Math.round(value * 1000) / 1000;

/**
 * Highest-scoring split of `text` into pieces from `scores` (piece → log probability).
 * best[i] is the best score for the first i characters; from[i] is where its last piece starts.
 * Returns null when some character cannot be covered by any piece.
 */
export function viterbi(text: string, scores: Readonly<Record<string, number>>, maxPieceLength = 16): Segmentation | null {
  const chars = Array.from(text);
  const n = chars.length;
  const best = new Array<number>(n + 1).fill(-Infinity);
  const from = new Array<number>(n + 1).fill(-1);
  best[0] = 0;

  for (let end = 1; end <= n; end += 1) {
    for (let start = Math.max(0, end - maxPieceLength); start < end; start += 1) {
      const piece = chars.slice(start, end).join("");
      const pieceScore = Object.hasOwn(scores, piece) ? scores[piece] : undefined;
      const candidate = (best[start] ?? -Infinity) + (pieceScore ?? -Infinity);
      if (pieceScore !== undefined && candidate > (best[end] ?? -Infinity)) {
        best[end] = candidate;
        from[end] = start;
      }
    }
  }
  if (n > 0 && from[n] === -1) return null;

  // Walk back from the end to recover the pieces.
  const pieces: string[] = [];
  for (let end = n; end > 0; end = from[end] ?? 0) {
    pieces.unshift(chars.slice(from[end] ?? 0, end).join(""));
  }
  return { pieces, score: round(best[n] ?? 0) };
}
// #endregion

// #region all-segmentations
/** Brute force: every split of `text` into known pieces. Exponential, so only for short words. */
export function allSegmentations(text: string, scores: Readonly<Record<string, number>>): Segmentation[] {
  const chars = Array.from(text);
  const results: Segmentation[] = [];
  const walk = (start: number, pieces: string[], score: number) => {
    if (start === chars.length) {
      results.push({ pieces, score: round(score) });
      return;
    }
    for (let end = start + 1; end <= chars.length; end += 1) {
      const piece = chars.slice(start, end).join("");
      if (Object.hasOwn(scores, piece)) walk(end, [...pieces, piece], score + (scores[piece] ?? 0));
    }
  };
  walk(0, [], 0);
  return results.sort((a, b) => b.score - a.score);
}
// #endregion

// #region split-special-tokens
export interface TextPart {
  text: string;
  special: boolean;
}

/** Splits text so that special tokens stay whole and never reach the normal tokenizer. */
export function splitOnSpecialTokens(text: string, specials: readonly string[]): TextPart[] {
  // Try longer specials first so "<|endoftext|>" wins over a shorter prefix.
  const ordered = specials.filter((s) => s.length > 0).sort((a, b) => b.length - a.length);
  const parts: TextPart[] = [];
  let plainStart = 0;
  let i = 0;
  while (i < text.length) {
    const special = ordered.find((candidate) => text.startsWith(candidate, i));
    if (special === undefined) {
      i += 1;
      continue;
    }
    if (plainStart < i) parts.push({ text: text.slice(plainStart, i), special: false });
    parts.push({ text: special, special: true });
    i += special.length;
    plainStart = i;
  }
  if (plainStart < text.length) parts.push({ text: text.slice(plainStart), special: false });
  return parts;
}
// #endregion

// #region add-special-tokens
export interface SpecialIds {
  bos: number;
  eos: number;
  pad: number;
}

export function addBosEos(ids: readonly number[], special: SpecialIds): number[] {
  return [special.bos, ...ids, special.eos];
}

/** Right-pads every sequence to the longest one; the mask marks real tokens (1) and padding (0). */
export function padBatch(
  sequences: readonly (readonly number[])[],
  padId: number,
): { ids: number[][]; attentionMask: number[][] } {
  const length = Math.max(0, ...sequences.map((sequence) => sequence.length));
  const fill = (count: number, value: number) => new Array<number>(count).fill(value);
  return {
    ids: sequences.map((sequence) => [...sequence, ...fill(length - sequence.length, padId)]),
    attentionMask: sequences.map((sequence) => [...fill(sequence.length, 1), ...fill(length - sequence.length, 0)]),
  };
}
// #endregion

// #region round-trip
/** The most important tokenizer test: does decode(encode(text)) give back the text? */
export function roundTrips(tokenizer: Tokenizer, text: string): boolean {
  return tokenizer.decode(tokenizer.encode(text)) === text;
}

/** True when the string contains a lone UTF-16 surrogate, which is not valid Unicode text. */
export function hasLoneSurrogate(text: string): boolean {
  return Array.from(text).some((char) => {
    const code = char.codePointAt(0) ?? 0;
    return code >= 0xd800 && code <= 0xdfff;
  });
}
// #endregion

// #region exercise-greedy-segment
/** Exercise solution: greedy longest-match over Unigram pieces, to compare with Viterbi. */
export function greedySegment(text: string, scores: Readonly<Record<string, number>>): Segmentation | null {
  const chars = Array.from(text);
  const pieces: string[] = [];
  let score = 0;
  let start = 0;
  while (start < chars.length) {
    let end = chars.length;
    while (end > start && !Object.hasOwn(scores, chars.slice(start, end).join(""))) end -= 1;
    if (end === start) return null;
    const piece = chars.slice(start, end).join("");
    pieces.push(piece);
    score += scores[piece] ?? 0;
    start = end;
  }
  return { pieces, score: round(score) };
}
// #endregion

// #region exercise-wordpiece-ids
/** Exercise solution: WordPiece tokens → IDs, with the unknown token's ID as a fallback. */
export function wordPieceIds(word: string, vocabulary: Vocabulary, unknownToken = "[UNK]"): number[] {
  const unknownId = lookupId(vocabulary, unknownToken) ?? -1;
  return wordPiece(word, vocabulary, unknownToken).map((piece) => lookupId(vocabulary, piece) ?? unknownId);
}
// #endregion

// #region exercise-strip-special-ids
/** Exercise solution: remove special-token IDs before showing text to a user. */
export function stripSpecialIds(ids: readonly number[], specialIds: readonly number[]): number[] {
  return ids.filter((id) => !specialIds.includes(id));
}
// #endregion

// #region exercise-first-mismatch
/** Exercise solution: where does a failed round trip first differ? -1 if the strings are equal. */
export function firstMismatch(expected: string, actual: string): number {
  const a = Array.from(expected);
  const b = Array.from(actual);
  for (let i = 0; i < Math.max(a.length, b.length); i += 1) {
    if (a[i] !== b[i]) return i;
  }
  return -1;
}
// #endregion
