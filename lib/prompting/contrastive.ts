/**
 * Contrastive examples: pairs of "do this" and "not this", each with a short explanation of why.
 * Pure formatting and checks; nothing here calls a model.
 */
import { normalizeForComparison } from "./demonstrations";
import { normalizeContent } from "./prompt-builder";

// #region contrastive-types
export type ExampleKind = "positive" | "negative";

export interface ContrastiveExample {
  readonly id: string;
  readonly kind: ExampleKind;
  readonly input: string;
  readonly output: string;
  /** Why the output is right (positive) or wrong (negative). */
  readonly explanation: string;
}
// #endregion

// #region format-contrastive
/** One example as text: a GOOD or AVOID label, the input and output, and the reason. */
export function formatContrastiveExample(example: ContrastiveExample, number: number): string {
  const label = example.kind === "positive" ? "GOOD" : "AVOID";
  const reason = normalizeContent(example.explanation);
  return [`${label} example ${number}`, `Input: ${normalizeContent(example.input)}`, `Output: ${normalizeContent(example.output)}`, ...(reason ? [`Why: ${reason}`] : [])].join("\n");
}

/** Usable examples (non-blank input and output), positives first, each group numbered from 1. */
export function buildContrastiveSection(examples: readonly ContrastiveExample[]): string {
  const usable = examples.filter((e) => e.input.trim() !== "" && e.output.trim() !== "");
  const positives = usable.filter((e) => e.kind === "positive").map((e, i) => formatContrastiveExample(e, i + 1));
  const negatives = usable.filter((e) => e.kind === "negative").map((e, i) => formatContrastiveExample(e, i + 1));
  return [...positives, ...negatives].join("\n\n");
}
// #endregion

// #region contrastive-issues
export type ContrastiveIssueCode = "contradiction" | "missing-explanation" | "no-positive" | "no-negative" | "incomplete";

export interface ContrastiveIssue {
  code: ContrastiveIssueCode;
  severity: "error" | "warning";
  ids: readonly string[];
  message: string;
}

/**
 * Contradiction (error): the same input and output appear as both GOOD and AVOID.
 * Warnings: an example without an explanation, a set with no positive or no negative example, or an
 * example with only one of input and output.
 */
export function findContrastiveIssues(examples: readonly ContrastiveExample[]): ContrastiveIssue[] {
  const issues: ContrastiveIssue[] = [];
  const usable = examples.filter((e) => e.input.trim() !== "" && e.output.trim() !== "");
  for (const e of examples) {
    if ((e.input.trim() === "") !== (e.output.trim() === "")) issues.push({ code: "incomplete", severity: "warning", ids: [e.id], message: "An example has an input or an output but not both, so it is left out." });
  }
  const key = (e: ContrastiveExample) => `${normalizeForComparison(e.input)}\u0000${normalizeForComparison(e.output)}`;
  for (const negative of usable.filter((e) => e.kind === "negative")) {
    const positive = usable.find((e) => e.kind === "positive" && key(e) === key(negative));
    if (positive) issues.push({ code: "contradiction", severity: "error", ids: [positive.id, negative.id], message: "The same input and output are shown as both GOOD and AVOID." });
  }
  for (const e of usable) {
    if (e.explanation.trim() === "") issues.push({ code: "missing-explanation", severity: "warning", ids: [e.id], message: `${e.kind === "positive" ? "A GOOD" : "An AVOID"} example has no explanation, so the model must guess what makes it ${e.kind === "positive" ? "right" : "wrong"}.` });
  }
  if (usable.length > 0 && !usable.some((e) => e.kind === "positive")) issues.push({ code: "no-positive", severity: "warning", ids: [], message: "There is no GOOD example: the prompt says what to avoid but never shows the target." });
  if (usable.length > 0 && !usable.some((e) => e.kind === "negative")) issues.push({ code: "no-negative", severity: "warning", ids: [], message: "There is no AVOID example, so this is ordinary few-shot prompting, not contrastive." });
  return issues.sort((a, b) => (a.severity === b.severity ? 0 : a.severity === "error" ? -1 : 1));
}
// #endregion
