/**
 * Input–output demonstrations for zero-, one- and few-shot prompting. Pure functions: the
 * technique is derived from the data, never stored, and nothing here calls a model.
 */
import { buildPrompt, normalizeContent, textStats } from "./prompt-builder";

// #region demonstration-types
/** One worked example shown to the model: an input and the output it should produce. */
export interface Demonstration {
  readonly id: string;
  readonly input: string;
  readonly output: string;
  /** Switched-off demonstrations stay in the editor but are left out of the prompt. */
  readonly enabled: boolean;
}

export type ShotTechnique = "zero-shot" | "one-shot" | "few-shot";
// #endregion

// #region active-demonstrations
/** Demonstrations that will appear in the prompt: enabled, with a non-blank input and output. */
export function activeDemonstrations(demonstrations: readonly Demonstration[]): Demonstration[] {
  return demonstrations.filter((d) => d.enabled && d.input.trim() !== "" && d.output.trim() !== "");
}

/** The technique is a property of the prompt, derived from how many demonstrations it contains. */
export function shotTechnique(activeCount: number): ShotTechnique {
  if (!Number.isInteger(activeCount) || activeCount < 0) throw new RangeError("activeCount must be a whole number ≥ 0");
  return activeCount === 0 ? "zero-shot" : activeCount === 1 ? "one-shot" : "few-shot";
}
// #endregion

// #region format-demonstrations
/** "Example 2\nInput: …\nOutput: …", with both fields cleaned the same way as prompt sections. */
export function formatDemonstration(demonstration: Demonstration, number: number): string {
  return `Example ${number}\nInput: ${normalizeContent(demonstration.input)}\nOutput: ${normalizeContent(demonstration.output)}`;
}

export interface ShotPromptInput {
  role?: string;
  instruction: string;
  constraints?: string;
  outputFormat?: string;
  demonstrations: readonly Demonstration[];
  /** The new input the model should answer. */
  query: string;
}

/**
 * The full prompt: the Milestone 01 sections (examples filled from the active demonstrations), then
 * the new input last, so it is the most recent text before generation starts.
 */
export function buildShotPrompt(input: ShotPromptInput): string {
  const examples = activeDemonstrations(input.demonstrations).map((d, i) => formatDemonstration(d, i + 1)).join("\n\n");
  const sections = buildPrompt({
    ...(input.role === undefined ? {} : { role: input.role }),
    task: input.instruction,
    ...(input.constraints === undefined ? {} : { constraints: input.constraints }),
    examples,
    ...(input.outputFormat === undefined ? {} : { outputFormat: input.outputFormat }),
  });
  const query = normalizeContent(input.query);
  return query === "" ? sections : [sections, `INPUT\n${query}`].filter((part) => part !== "").join("\n\n");
}
// #endregion

// #region demonstration-issues
export type DemonstrationIssueCode = "conflicting" | "duplicate" | "single-label" | "unknown-label" | "incomplete";

export interface DemonstrationIssue {
  code: DemonstrationIssueCode;
  severity: "error" | "warning";
  /** The demonstrations involved, in editor order. */
  ids: readonly string[];
  message: string;
}

/**
 * Compares inputs after Unicode normalisation (NFC), trimming, collapsing whitespace and
 * lower-casing, so "Café" and "café" (decomposed) count as the same input.
 */
export function normalizeForComparison(text: string): string {
  return text.normalize("NFC").trim().replace(/\s+/g, " ").toLowerCase();
}

/**
 * Problems a demonstration set can teach the model. Conflicts (same input, different outputs) are
 * errors: the examples contradict each other. The rest are warnings. `labels`, when given, is the
 * allowed output set (e.g. ticket categories).
 */
export function findDemonstrationIssues(demonstrations: readonly Demonstration[], labels?: readonly string[]): DemonstrationIssue[] {
  const issues: DemonstrationIssue[] = [];
  for (const d of demonstrations) {
    if (d.enabled && (d.input.trim() === "") !== (d.output.trim() === "")) {
      issues.push({ code: "incomplete", severity: "warning", ids: [d.id], message: "An enabled example has an input or an output but not both, so it is left out of the prompt." });
    }
  }
  const active = activeDemonstrations(demonstrations);
  active.forEach((d, i) => {
    const key = normalizeForComparison(d.input);
    const earlier = active.slice(0, i).filter((e) => normalizeForComparison(e.input) === key);
    const conflict = earlier.find((e) => normalizeForComparison(e.output) !== normalizeForComparison(d.output));
    if (conflict) issues.push({ code: "conflicting", severity: "error", ids: [conflict.id, d.id], message: `Two examples give the same input different outputs (“${normalizeContent(conflict.output)}” and “${normalizeContent(d.output)}”). The demonstrations contradict each other.` });
    else if (earlier.length > 0) issues.push({ code: "duplicate", severity: "warning", ids: [earlier[0]?.id ?? d.id, d.id], message: "Two examples are identical. The repeat adds length but no new information." });
    if (labels && !labels.some((label) => normalizeForComparison(label) === normalizeForComparison(d.output))) {
      issues.push({ code: "unknown-label", severity: "warning", ids: [d.id], message: `“${normalizeContent(d.output)}” is not one of the allowed outputs (${labels.join(", ")}).` });
    }
  });
  const outputs = active.map((d) => normalizeForComparison(d.output));
  if (active.length >= 2 && outputs.every((o) => o === outputs[0])) {
    issues.push({ code: "single-label", severity: "warning", ids: active.map((d) => d.id), message: "Every example has the same output, which can bias the model towards that answer." });
  }
  return issues.sort((a, b) => (a.severity === b.severity ? 0 : a.severity === "error" ? -1 : 1));
}
// #endregion

/** Character statistics of a built prompt (code points; never tokens). */
export const promptStats = textStats;
