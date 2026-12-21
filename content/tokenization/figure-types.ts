/**
 * Data for the Module 01 (Tokenization) lesson figures. Every value is computed by lib/tokenization
 * in ./lesson-figures.ts from the lab's small educational vocabularies; components/tokenization
 * only draws. None of these IDs or splits come from a production tokenizer.
 */

/** One token as drawn: its text (spaces kept), an optional ID, and whether it is special or unknown. */
export interface FigureToken {
  text: string;
  id?: number;
  special?: boolean;
  unknown?: boolean;
  /** Highlighted as new in this step (BPE merges). */
  fresh?: boolean;
}

export interface BpeFigureStep {
  /** e.g. "Merge 1: `u` + `g` → `ug`". */
  label: string;
  note: string;
  /** The pair counts BEFORE this step's merge (best first, at most a handful); `chosen` marks the merged pair. */
  pairs: readonly { left: string; right: string; count: number; chosen: boolean }[];
  /** The corpus AFTER this step: each word's symbols and its count. */
  words: readonly { symbols: readonly FigureToken[]; count: number }[];
  vocabulary: readonly FigureToken[];
}

export type TokenizationFigure =
  | {
      kind: "granularity";
      caption: string;
      note?: string;
      text: string;
      variants: readonly { label: string; note: string; tokens: readonly FigureToken[]; vocabularySize: number }[];
    }
  | { kind: "bpeTraining"; caption: string; note?: string; steps: readonly BpeFigureStep[] }
  | {
      kind: "vocabularySize";
      caption: string;
      note?: string;
      text: string;
      points: readonly { merges: number; vocabularySize: number; tokens: readonly FigureToken[] }[];
    }
  | {
      kind: "bytes";
      caption: string;
      note?: string;
      text: string;
      characters: readonly { char: string; codePoint: string; bytes: readonly { hex: string; role: "ascii" | "lead" | "continuation" }[] }[];
    }
  | {
      kind: "wordpiece";
      caption: string;
      note?: string;
      word: string;
      /** Each lookup tried, in order, with the pieces accepted so far after it. */
      attempts: readonly { start: number; end: number; candidate: string; found: boolean; pieces: readonly string[] }[];
    }
  | {
      kind: "padding";
      caption: string;
      note?: string;
      rows: readonly { text: string; tokens: readonly FigureToken[]; mask: readonly (0 | 1)[] }[];
    };
