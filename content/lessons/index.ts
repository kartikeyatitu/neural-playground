/**
 * Lesson registry: which modules have a full Learn lesson.
 * Adding a lesson for another module = write content/lessons/<module>.ts and add it here.
 */
import type { ModuleId } from "../modules";
import { embeddingsLesson } from "./embeddings";
import { multiHeadAttentionLesson } from "./multi-head-attention";
import { positionalEncodingLesson } from "./positional-encoding";
import { selfAttentionLesson } from "./self-attention";
import { transformerArchitecturesLesson } from "./transformer-architectures";
import { llmInferenceLesson } from "./llm-inference";
import { tokenizationLesson } from "./tokenization";
import { transformerBlocksLesson } from "./transformer-blocks";
import { messagesAndRolesLesson } from "./messages-and-roles";
import { promptFundamentalsLesson } from "./prompt-fundamentals";
import { promptingTechniquesLesson } from "./prompting-techniques";
import type { Lesson, LessonBlock, PipelineOutput, TokenPiece } from "./types";

const LESSONS: Partial<Record<ModuleId, Lesson>> = {
  tokenization: tokenizationLesson,
  embeddings: embeddingsLesson,
  "positional-encoding": positionalEncodingLesson,
  "self-attention": selfAttentionLesson,
  "multi-head-attention": multiHeadAttentionLesson,
  "transformer-blocks": transformerBlocksLesson,
  "transformer-architectures": transformerArchitecturesLesson,
  "llm-inference": llmInferenceLesson,
  "prompt-fundamentals": promptFundamentalsLesson,
  "messages-and-roles": messagesAndRolesLesson,
  "prompting-techniques": promptingTechniquesLesson,
};

export function getLesson(id: ModuleId): Lesson | undefined {
  return LESSONS[id];
}

export function getAllLessons(): Lesson[] {
  return Object.values(LESSONS);
}

/**
 * The visible text of each token chip (e.g. " split" → "split"). Token IDs are
 * deliberately excluded: a reader glances at them, they don't read them as words.
 */
function pieceText(pieces: readonly TokenPiece[]): string[] {
  return pieces.map((piece) => piece.text.trim()).filter((text) => text !== "");
}

function outputText(output: PipelineOutput): string[] {
  return output.kind === "text" ? [output.value] : pieceText(output.pieces);
}

/** Every string a reader sees in a block, used for word counts. */
function blockText(block: LessonBlock): string[] {
  switch (block.type) {
    case "paragraph":
      return [block.text];
    case "list":
      return [...block.items];
    case "callout":
      return [block.title, block.text];
    case "definitions":
      return block.items.flatMap((item) => [item.term, item.definition]);
    case "tokens":
      return [block.caption, block.source, block.note ?? "", ...pieceText(block.pieces)];
    case "table":
      return [block.caption, ...block.columns, ...block.rows.flat()];
    case "flow":
      // Stage labels only: details are short examples such as IDs ("17, 942"), not prose.
      return [block.caption, block.note ?? "", ...block.steps.map((step) => step.label)];
    case "pipeline":
      return [
        block.caption,
        block.note ?? "",
        ...block.steps.flatMap((step) => [step.title, step.description, ...outputText(step.output)]),
      ];
    case "formula":
      // The expression is read symbol by symbol, not as prose; its definitions are prose.
      return [block.caption, ...block.where.map((item) => item.meaning)];
    case "matrix":
      // Numbers are glanced at, not read: only captions, labels and notes count.
      return [block.caption, block.note ?? "", ...block.rowLabels, ...block.columnLabels];
    case "related":
      return block.items.map((item) => item.label);
    case "vectors":
      return [block.caption, block.note ?? "", ...block.points.map((point) => point.label)];
    case "heatmap":
      // Like a matrix: the numbers are glanced at; captions and axis names are read.
      return [block.caption, block.note ?? "", block.rowAxis, block.columnAxis];
    case "series":
      return [block.caption, block.note ?? "", block.xLabel, block.yLabel, ...block.series.map((s) => s.label)];
    case "check":
      // Questions and options are read before answering; explanations appear only afterwards.
      return block.questions.flatMap((q) => [q.question, ...q.options]);
    // Matrix-like figures: numbers are glanced at; captions, names and notes are read.
    case "tensor":
      return [block.caption, block.note ?? "", block.tensor.name];
    case "projection":
      return [block.caption, block.note ?? "", block.input.name, ...block.branches.flatMap((b) => [b.weight.name, b.output.name])];
    case "matmul":
      return [block.caption, block.note ?? "", block.working];
    case "softmax":
    case "contributions":
    case "mask":
    case "attention":
      return [block.caption, block.note ?? ""];
    case "tokenFocus":
      return [block.caption, block.note, ...block.variants.flatMap((variant) => [variant.label, ...variant.tokens])];
    case "multiHead":
    case "llm":
    case "tokenization":
      // Figures: the caption and note are read; numbers and labels are glanced at.
      return [block.figure.caption, block.figure.note ?? ""];
    case "prompting": {
      const f = block.figure;
      // A technique profile is prose in a grid: every item is read.
      if (f.kind === "profile") return [f.technique, ...f.advantages, ...f.limitations, ...f.useCases, ...f.mistakes];
      return [f.caption, f.note];
    }
  }
}

export function countWords(text: string): number {
  return text.split(/\s+/).filter(Boolean).length;
}

/** Typical silent-reading speed for instructional text. */
export const WORDS_PER_MINUTE = 200;

/**
 * Words a reader sees in a lesson: prose, captions, table cells, token chips and
 * pipeline outputs, plus any extra strings shown on the page (e.g. the module
 * introduction and objectives). Token IDs are not counted.
 */
export function countLessonWords(lesson: Lesson, extraText: readonly string[] = []): number {
  const strings = [
    ...extraText,
    ...lesson.summary,
    ...lesson.sections.flatMap((section) => [
      section.title,
      section.objective ?? "",
      ...section.blocks.flatMap(blockText),
    ]),
  ];
  return strings.reduce((total, text) => total + countWords(text), 0);
}

/** Approximate reading time in whole minutes, never less than 1. */
export function estimateReadingMinutes(lesson: Lesson, extraText: readonly string[] = []): number {
  return Math.max(1, Math.round(countLessonWords(lesson, extraText) / WORDS_PER_MINUTE));
}
