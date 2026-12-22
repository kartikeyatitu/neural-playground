import type { TensorData } from "../lessons/types";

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

/** One matrix in a code trace, with what to highlight (the same options as the Learn figures' tensors). */
export interface TraceTensor {
  tensor: TensorData;
  /** Columns per head: tints the column blocks in head colours. */
  groupWidth?: number;
  /** The head this tensor belongs to (tints it in that head's colour). */
  headOffset?: number;
  /** With groupWidth: dims every column block except this head's. */
  focusHead?: number;
  highlightRow?: number;
  highlightColumn?: number;
  highlightCell?: readonly [number, number];
}

/** One step of a code trace: the line that runs, what it does, and the data it touches. */
export interface TraceStep {
  /** Appears verbatim in one line of the trace's snippet (checked by a test). */
  line: string;
  title: string;
  note: string;
  tensors: readonly TraceTensor[];
  /** Scalars and short vectors at this step, e.g. “width = 4”. */
  values?: readonly { label: string; value: string }[];
}

export interface CodeTrace {
  snippet: string;
  caption: string;
  steps: readonly TraceStep[];
}

/** A worked-example row: what is computed, how, and the result (computed by the library). */
export interface WorkedRow {
  label: string;
  working: string;
  result: string;
}

/** One stage of a module's pipeline diagram: the function that implements it and its output shape. */
export interface PipelineStage {
  id: string;
  label: string;
  fn: string;
  shape: string;
}

/**
 * A traced Implement lesson (Modules 06–08; Module 05 uses the same parts in its own type). Code is
 * never written here: lessons name snippets of the real source, and every number and trace is
 * computed by the module's library.
 */
export interface TracedLessonContent<Id extends string> {
  id: Id;
  objectives: readonly string[];
  concept: readonly string[];
  /** How this lesson connects to the Learn lesson and the Experiment lab. */
  connection: string;
  formula: { caption: string; expression: string; where: readonly { symbol: string; meaning: string }[] };
  /** Every input and output with its shape: [name, shape, meaning]. */
  shapes: readonly (readonly [string, string, string])[];
  /** Stage ids of the module's pipeline diagram to highlight. */
  diagram: { caption: string; highlight: readonly string[] };
  worked: readonly WorkedRow[];
  trace: CodeTrace;
  interpretation: string;
  code: readonly { snippet: string; caption: string }[];
  /** A line-by-line walkthrough; each `line` appears verbatim in its snippet (checked by a test). */
  walkthrough: readonly { snippet: string; line: string; explanation: string }[];
  sharedCode: readonly { snippet: string; caption: string }[];
  concepts: readonly { name: string; why: string }[];
  complexity: { time: string; auxiliary: string; total: string; note: string };
  mistakes: readonly { mistake: string; consequence: string }[];
  related: readonly { label: string; href: string }[];
  quiz: readonly QuizQuestion[];
}

/** A traced course's introduction. */
export interface TracedCourseIntroduction {
  problem: readonly string[];
  build: readonly string[];
  concepts: readonly { name: string; why: string }[];
  complexity: readonly string[];
  simplified: readonly string[];
}

/**
 * A guided Implement lesson for the Prompt Engineering modules. These modules have no tensors or
 * formulas, so instead of a trace the lesson walks through application code: types, pure
 * functions, React state and tests. Code is never written here: lessons name snippets of the
 * real source, and every worked result is computed by the module's library.
 */
export interface GuidedLessonContent<Id extends string> {
  id: Id;
  title: string;
  summary: string;
  objectives: readonly string[];
  concept: readonly string[];
  code: readonly { snippet: string; caption: string }[];
  /** A line-by-line walkthrough; each `line` appears verbatim in its snippet (checked by a test). */
  walkthrough: readonly { snippet: string; line: string; explanation: string }[];
  /** How data moves through this lesson's code, one step per item. */
  dataFlow: readonly string[];
  worked: { caption: string; rows: readonly WorkedRow[] };
  concepts: readonly { name: string; why: string }[];
  complexity?: { time: string; auxiliary: string; total: string; note: string };
  alternatives: readonly { option: string; tradeOff: string }[];
  exercises: readonly { task: string; hint: string; solution: string }[];
  mistakes: readonly { mistake: string; consequence: string }[];
  related: readonly { label: string; href: string }[];
  quiz: readonly QuizQuestion[];
}
