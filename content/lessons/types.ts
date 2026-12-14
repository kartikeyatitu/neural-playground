/**
 * Typed structure for "Learn" lessons. Lessons are plain data: the UI in
 * components/learn/lesson renders any lesson without knowing its topic.
 *
 * Inline text in any string field may contain `backtick` spans, which render as code.
 */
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
    };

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
  /** Key takeaways shown at the end of the lesson. */
  summary: readonly string[];
}
