/**
 * Types shared by every Implement course (Tokenization, Embeddings, …).
 * Inline `code` in text renders as code.
 */

export interface QuizQuestion {
  question: string;
  options: readonly string[];
  /** Index of the correct option. */
  answer: number;
  explanation: string;
}
