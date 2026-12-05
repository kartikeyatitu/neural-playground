import type { PipelineStageId } from "../../../content/experiments/tokenization/lab-content";
import { DEFAULT_PRESET } from "../../../content/experiments/tokenization/presets";
import type { AlgorithmId, BpeMode } from "../../../lib/tokenization/types";

/**
 * The lab's interaction state as a pure reducer, so every interaction can be unit-tested
 * without a browser. `draft` is what is in the editor; `text` is what the lab last ran on.
 */
export interface LabState {
  draft: string;
  text: string;
  algorithm: AlgorithmId;
  bpeMode: BpeMode;
  stage: PipelineStageId;
  selectedToken: number | null;
  /** 0 = initial symbols; n = after n merges. */
  bpeStep: number;
  playing: boolean;
  /** The chunk (pre-tokenized word) shown in the WordPiece and Unigram explorers. */
  focusChunk: number;
}

export type BpeStepTarget = "next" | "previous" | "start" | "end";

export type LabAction =
  | { type: "edit"; text: string }
  | { type: "run" }
  | { type: "loadPreset"; text: string }
  | { type: "clear" }
  | { type: "reset" }
  | { type: "selectAlgorithm"; algorithm: AlgorithmId }
  | { type: "setBpeMode"; mode: BpeMode }
  | { type: "selectStage"; stage: PipelineStageId }
  | { type: "selectToken"; index: number; chunkIndex: number }
  | { type: "clearSelection" }
  | { type: "focusChunk"; index: number }
  | { type: "bpeStep"; target: BpeStepTarget | number; total: number }
  | { type: "play"; total: number }
  | { type: "pause" }
  | { type: "tick"; total: number };

export const INITIAL_LAB_STATE: LabState = {
  draft: DEFAULT_PRESET.text,
  text: DEFAULT_PRESET.text,
  algorithm: "bpe",
  bpeMode: "character",
  stage: "model",
  selectedToken: null,
  bpeStep: 0,
  playing: false,
  focusChunk: 0,
};

/** Clears everything that depends on the current tokenization. */
const freshResult = { selectedToken: null, bpeStep: 0, playing: false, focusChunk: 0 } as const;

const clamp = (value: number, total: number) => Math.min(Math.max(value, 0), Math.max(total, 0));

export function labReducer(state: LabState, action: LabAction): LabState {
  switch (action.type) {
    case "edit":
      return { ...state, draft: action.text };
    case "run":
      return { ...state, text: state.draft, ...freshResult };
    case "loadPreset":
      return { ...state, draft: action.text, text: action.text, ...freshResult };
    case "clear":
      return { ...state, draft: "" };
    case "reset":
      return INITIAL_LAB_STATE;
    case "selectAlgorithm":
      return action.algorithm === state.algorithm ? state : { ...state, algorithm: action.algorithm, ...freshResult };
    case "setBpeMode":
      return action.mode === state.bpeMode ? state : { ...state, bpeMode: action.mode, ...freshResult };
    case "selectStage":
      return { ...state, stage: action.stage };
    case "selectToken":
      return state.selectedToken === action.index
        ? { ...state, selectedToken: null }
        : { ...state, selectedToken: action.index, focusChunk: action.chunkIndex };
    case "clearSelection":
      return { ...state, selectedToken: null };
    case "focusChunk":
      return { ...state, focusChunk: Math.max(action.index, 0) };
    case "bpeStep": {
      const targets: Record<BpeStepTarget, number> = {
        next: state.bpeStep + 1,
        previous: state.bpeStep - 1,
        start: 0,
        end: action.total,
      };
      const target = typeof action.target === "number" ? action.target : targets[action.target];
      return { ...state, bpeStep: clamp(target, action.total), playing: false };
    }
    case "play":
      if (action.total <= 0) return state;
      // Playing from the end starts again from the beginning.
      return { ...state, playing: true, bpeStep: state.bpeStep >= action.total ? 0 : state.bpeStep };
    case "pause":
      return { ...state, playing: false };
    case "tick": {
      if (!state.playing) return state;
      const bpeStep = clamp(state.bpeStep + 1, action.total);
      return { ...state, bpeStep, playing: bpeStep < action.total };
    }
  }
}

export const isDirty = (state: LabState) => state.draft !== state.text;
