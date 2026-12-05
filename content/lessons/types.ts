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
    };

export interface LessonSection {
  /** URL fragment and anchor target, e.g. "vocabulary" → #vocabulary. */
  id: string;
  title: string;
  blocks: readonly LessonBlock[];
}

export interface Lesson {
  moduleId: ModuleId;
  sections: readonly LessonSection[];
  /** Key takeaways shown at the end of the lesson. */
  summary: readonly string[];
}
