/**
 * Typed structure for "Learn" lessons. Lessons are plain data: the UI in
 * components/learn/lesson renders any lesson without knowing its topic.
 *
 * Inline text in any string field may contain `backtick` spans, which render as code.
 */
import type { QuizQuestion } from "../implement/types";
import type { LlmFigure } from "../llm/figure-types";
import type { MultiHeadFigure } from "../multi-head-attention/figure-types";
import type { PromptingFigure } from "../prompt-engineering/figure-types";
import type { TokenizationFigure } from "../tokenization/figure-types";
import type { ModuleId } from "../modules";

/** One token in an example. `text` keeps its real spacing, e.g. " cat" with a leading space. */
export interface TokenPiece {
  text: string;
  /** Token ID to display under the piece. */
  id?: number;
  /** Structural tokens such as <bos>; these are not part of the source text. */
  special?: boolean;
}

export type PipelineOutput =
  | { kind: "text"; value: string }
  | { kind: "pieces"; pieces: readonly TokenPiece[] };

export interface PipelineStep {
  title: string;
  description: string;
  output: PipelineOutput;
}

/** One stage in a "flow" diagram: either data ("Token IDs") or a step that transforms it ("Tokenizer"). */
export interface FlowStep {
  label: string;
  kind: "data" | "process";
  /** Short example shown under data stages, e.g. "17, 942". */
  detail?: string;
}

/** A symbol used in a formula and what it stands for. */
export interface FormulaSymbol {
  symbol: string;
  meaning: string;
}

/** A labelled point in a 2D vector diagram. */
export interface PlotPoint {
  label: string;
  x: number;
  y: number;
}

/** A token selected from a matrix by its ID, for lookup diagrams. */
export interface LookupToken {
  text: string;
  id: number;
}

export type LessonBlock =
  | { type: "paragraph"; text: string }
  | { type: "list"; ordered?: boolean; items: readonly string[] }
  | { type: "callout"; tone: "note" | "caution"; title: string; text: string }
  | { type: "definitions"; items: readonly { term: string; definition: string }[] }
  | {
      type: "tokens";
      caption: string;
      /** The text the pieces were taken from; non-special pieces must join back into it. */
      source: string;
      pieces: readonly TokenPiece[];
      note?: string;
    }
  | {
      type: "table";
      caption: string;
      columns: readonly string[];
      rows: readonly (readonly string[])[];
    }
  | { type: "flow"; caption: string; steps: readonly FlowStep[]; note?: string }
  | {
      type: "pipeline";
      caption: string;
      /** Original input; every "pieces" output (minus special tokens) must join back into it. */
      source: string;
      steps: readonly PipelineStep[];
      note?: string;
    }
  | {
      /** A formula in plain Unicode (no markup), with every symbol defined. */
      type: "formula";
      caption: string;
      expression: string;
      where: readonly FormulaSymbol[];
    }
  | {
      /**
       * A small numeric matrix such as an embedding table. With `lookup`, the rows those
       * token IDs select are highlighted and shown again, in order, as the output.
       */
      type: "matrix";
      caption: string;
      rowLabels: readonly string[];
      columnLabels: readonly string[];
      values: readonly (readonly number[])[];
      lookup?: readonly LookupToken[];
      note?: string;
    }
  | {
      /**
       * A 2D diagram of vectors. Points are drawn from the origin when `fromOrigin` is set;
       * `arrows` join two points by label; `angle` marks the angle between two points' vectors.
       */
      type: "vectors";
      caption: string;
      axisLabels: readonly [string, string];
      points: readonly PlotPoint[];
      fromOrigin?: boolean;
      arrows?: readonly { from: string; to: string; dashed?: boolean }[];
      angle?: readonly [string, string];
      note?: string;
    }
  | {
      /** Links to the matching hands-on pages (Experiment explorers, Implement lessons). */
      type: "related";
      items: readonly { label: string; href: string; kind: "experiment" | "implement" }[];
    }
  | {
      /**
       * A grid of numbers coloured on a diverging scale (negative / zero / positive), e.g.
       * positions × dimensions. Every value is also listed in a table, so colour is never the
       * only way to read it.
       */
      type: "heatmap";
      caption: string;
      /** What the rows and columns are, e.g. "Position" and "Dimension". */
      rowAxis: string;
      columnAxis: string;
      rowLabels: readonly string[];
      columnLabels: readonly string[];
      values: readonly (readonly number[])[];
      /** The values shown at full colour; anything beyond is clamped. */
      range: readonly [number, number];
      note?: string;
    }
  | {
      /** Line chart of several series sampled at the same x values, e.g. sine waves across positions. */
      type: "series";
      caption: string;
      xLabel: string;
      yLabel: string;
      x: readonly number[];
      series: readonly { label: string; values: readonly number[] }[];
      /** Fixed y-axis range; defaults to the data's range. */
      yRange?: readonly [number, number];
      note?: string;
    }
  | {
      /** Multiple-choice knowledge check; answers are explained after the reader checks. */
      type: "check";
      questions: readonly QuizQuestion[];
    }
  | {
      /** One named matrix with its shape, e.g. “Q [3 × 4]”. −Infinity is shown as −∞ (a masked score). */
      type: "tensor";
      caption: string;
      tensor: TensorData;
      note?: string;
    }
  | {
      /** One input X projected by several learned matrices (Wq, Wk, Wv), each on its own labelled lane. */
      type: "projection";
      caption: string;
      input: TensorData;
      branches: readonly { role: "query" | "key" | "value"; weight: TensorData; output: TensorData }[];
      note?: string;
    }
  | {
      /** left · right = result, with one row of `left`, one column of `right` and their result cell highlighted. */
      type: "matmul";
      caption: string;
      left: TensorData;
      right: TensorData;
      result: TensorData;
      row: number;
      column: number;
      /** The highlighted cell's arithmetic, e.g. "1·2 + 1·0 + … = 4". */
      working: string;
      note?: string;
    }
  | {
      /** Softmax of one row, step by step: scores, minus the max, exponentials, their total, weights. */
      type: "softmax";
      caption: string;
      labels: readonly string[];
      scores: readonly number[];
      max: number;
      shifted: readonly number[];
      exponentials: readonly number[];
      total: number;
      weights: readonly number[];
      note?: string;
    }
  | {
      /** One query's output as a weighted sum: wⱼ · vⱼ for each key, then their sum. */
      type: "contributions";
      caption: string;
      query: string;
      keys: readonly string[];
      weights: readonly number[];
      values: readonly (readonly number[])[];
      contributions: readonly (readonly number[])[];
      output: readonly number[];
      note?: string;
    }
  | {
      /** Which keys each query may attend to: ✓ allowed, ✗ blocked. */
      type: "mask";
      caption: string;
      rowLabels: readonly string[];
      columnLabels: readonly string[];
      allowed: readonly (readonly boolean[])[];
      note?: string;
    }
  | {
      /**
       * Attention weights as a heatmap with token labels on both axes. The reader picks a query row
       * and sees its distribution over the keys. Blocked cells (allowed = false) are marked ✗.
       */
      type: "attention";
      caption: string;
      rowLabels: readonly string[];
      columnLabels: readonly string[];
      weights: readonly (readonly number[])[];
      allowed?: readonly (readonly boolean[])[];
      note?: string;
    }
  | {
      /**
       * Hand-made attention from one focus token over a sentence, in several variants the reader can
       * switch between. Always illustrative, never trained weights; the note must say so.
       */
      type: "tokenFocus";
      caption: string;
      variants: readonly { label: string; tokens: readonly string[]; focus: number; weights: readonly number[] }[];
      note: string;
    }
  | {
      /** A Multi-Head Attention figure (components/multi-head): data computed by lib/attention, drawn by the figure. */
      type: "multiHead";
      figure: MultiHeadFigure;
    }
  | {
      /** A figure of Modules 06–08 (components/llm): data computed by the module libraries, drawn by the figure. */
      type: "llm";
      figure: LlmFigure;
    }
  | {
      /** A Tokenization figure (components/tokenization): data computed by lib/tokenization, drawn by the figure. */
      type: "tokenization";
      figure: TokenizationFigure;
    }
  | {
      /** A Prompt Engineering figure (components/prompting): static, computed from lib/prompting. */
      type: "prompting";
      figure: PromptingFigure;
    };

/** A matrix as displayed: name, row and column labels, values; −Infinity marks a masked entry. */
export interface TensorData {
  /** Short name shown with the shape, e.g. "Q" or "S × ½". */
  name: string;
  rowLabels: readonly string[];
  columnLabels: readonly string[];
  values: readonly (readonly number[])[];
  /** Decimal places; default 2. */
  digits?: number;
}

/** A group of consecutive sections shown under one heading and in the table of contents. */
export interface LessonChapter {
  title: string;
  sectionIds: readonly string[];
}

export interface LessonSection {
  /** URL fragment and anchor target, e.g. "vocabulary" → #vocabulary. */
  id: string;
  title: string;
  /** What the reader should be able to do after this section, shown under its heading. */
  objective?: string;
  blocks: readonly LessonBlock[];
}

export interface Lesson {
  moduleId: ModuleId;
  sections: readonly LessonSection[];
  /**
   * Optional chapters: every section in exactly one chapter, in order. Lessons without chapters
   * render their sections as one flat list.
   */
  chapters?: readonly LessonChapter[];
  /** Key takeaways shown at the end of the lesson. */
  summary: readonly string[];
}
