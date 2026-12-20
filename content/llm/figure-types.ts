/**
 * Data for the figures of Modules 06–08 (Transformer Blocks, Transformer Architectures, LLM
 * Inference). Every number is computed by the module libraries in content/<module>/lesson-figures.ts;
 * the components in components/llm only draw. Eight kinds cover the three modules.
 */
import type { TensorData } from "../lessons/types";

/** Colour roles shared by all three modules, so the same thing is always the same colour. */
export type Tone = "input" | "attention" | "ffn" | "norm" | "residual" | "output" | "logits" | "cache" | "muted";

/** A matrix in a figure, with optional emphasis (as the Implement code traces). */
export interface FigureTensor {
  tensor: TensorData;
  tone?: Tone;
  highlightRow?: number;
  highlightColumn?: number;
}

export interface FigureVector {
  name: string;
  values: readonly number[];
  tone: Tone;
  /** Short text under the bars, e.g. “μ = 2.5, σ = 1.12”. */
  note?: string;
}

/** A node of an architecture diagram: a tensor, an operation, a residual sub-layer, or a side input. */
export type DiagramNode =
  | { kind: "io"; label: string; shape?: string }
  | { kind: "op"; label: string; detail?: string; tone: Tone }
  | { kind: "sublayer"; label?: string; residual: boolean; nodes: readonly DiagramNode[] }
  | { kind: "input"; label: string; tone: Tone };

export interface DiagramColumn {
  title: string;
  /** e.g. “× N” for a repeated stack. */
  repeat?: string;
  nodes: readonly DiagramNode[];
}

export interface DistributionVariant {
  label: string;
  /** One probability per token (0–1). */
  probabilities: readonly number[];
  /** Tokens still allowed after filtering; omitted = all. */
  kept?: readonly boolean[];
  /** The chosen token, if any. */
  selected?: number;
  /** Draw the cumulative probability (sorted order) with this threshold, e.g. top-p. */
  threshold?: number;
  /** Sort tokens by probability before drawing. */
  sorted?: boolean;
  note: string;
}

export interface GenerationStep {
  /** The sequence so far, ending with the new token. */
  tokens: readonly string[];
  /** Index in `tokens` of the token produced at this step (−1 for the prompt only). */
  newIndex: number;
  note: string;
  /** Top candidates and their probabilities at this step. */
  candidates?: readonly { token: string; probability: number }[];
  /** KV cache: positions stored before this step and how many were computed now. */
  cache?: { stored: number; computed: number };
}

export type LlmFigure =
  | { kind: "stages"; caption: string; note?: string; stages: readonly { label: string; note: string; tensors: readonly FigureTensor[]; vectors?: readonly FigureVector[] }[] }
  | { kind: "vectors"; caption: string; note?: string; features: readonly string[]; variants: readonly { label: string; note: string; vectors: readonly FigureVector[] }[] }
  | {
      kind: "curves";
      caption: string;
      note?: string;
      xs: readonly number[];
      curves: readonly { label: string; tone: Tone; ys: readonly number[]; dashed?: boolean }[];
      /** Positions the reader can step through, with every curve's value there. */
      probes: readonly { x: number; values: readonly number[] }[];
    }
  | { kind: "diagram"; caption: string; note?: string; variants: readonly { label: string; note: string; columns: readonly DiagramColumn[] }[] }
  | { kind: "masks"; caption: string; note?: string; grids: readonly { label: string; rows: readonly string[]; columns: readonly string[]; allowed: readonly (readonly boolean[])[]; tone: Tone; note?: string }[] }
  | { kind: "distribution"; caption: string; note?: string; tokens: readonly string[]; variants: readonly DistributionVariant[] }
  | { kind: "generation"; caption: string; note?: string; steps: readonly GenerationStep[] }
  | { kind: "bars"; caption: string; note?: string; unit: string; groups: readonly { label: string; parts: readonly { label: string; value: number; tone: Tone }[] }[] };
