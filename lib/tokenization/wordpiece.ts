import { lookup } from "./text-processing";
import type { Vocabulary, WordPieceAttempt, WordPieceSegmentation } from "./types";

export const CONTINUATION_PREFIX = "##";

/**
 * Greedy longest-match-first segmentation, as used by BERT's WordPiece tokenizer.
 * From the current position, try the longest remaining substring; if it is not in the
 * vocabulary, drop one character from the end and try again. Pieces after the first carry
 * the "##" prefix. If nothing matches at some position, the whole word becomes the unknown
 * token (BERT does not keep the pieces it already found).
 */
export function segmentWordPiece(word: string, vocabulary: Vocabulary, maxCharacters = 100): WordPieceSegmentation {
  const characters = Array.from(word);
  const attempts: WordPieceAttempt[] = [];

  if (characters.length > maxCharacters) {
    return { word, characters, attempts, pieces: [], failedAt: 0, tooLong: true };
  }

  const pieces: string[] = [];
  let start = 0;
  while (start < characters.length) {
    let match: string | null = null;
    let end = characters.length;
    while (start < end) {
      const text = characters.slice(start, end).join("");
      const candidate = start > 0 ? CONTINUATION_PREFIX + text : text;
      const found = lookup(vocabulary.ids, candidate) !== undefined;
      attempts.push({ start, end, candidate, found });
      if (found) {
        match = candidate;
        break;
      }
      end -= 1;
    }
    if (match === null) {
      return { word, characters, attempts, pieces: [], failedAt: start, tooLong: false };
    }
    pieces.push(match);
    start = end;
  }

  return { word, characters, attempts, pieces, failedAt: null, tooLong: false };
}
