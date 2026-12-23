/**
 * Task decomposition: one prompt with numbered steps (single call), or one call per step whose
 * output feeds the next (multi-call, the start of prompt chaining). The multi-call plan is a
 * description of a workflow; nothing here executes it.
 */
import { buildPrompt, normalizeContent } from "./prompt-builder";

// #region decomposition-types
export interface TaskStep {
  readonly id: string;
  readonly title: string;
  readonly instruction: string;
}

/** One call of a conceptual multi-call workflow. */
export interface PlannedCall {
  number: number;
  title: string;
  /** What the call receives: the goal, and the previous call's output from call 2 on. */
  inputs: readonly string[];
  instruction: string;
  /** What the application can check before the next call starts. */
  checkpoint: string;
}
// #endregion

// #region single-call-prompt
/** Steps with a title or an instruction, in order. */
export function usableSteps(steps: readonly TaskStep[]): TaskStep[] {
  return steps.filter((s) => s.title.trim() !== "" || s.instruction.trim() !== "");
}

/** All steps in one prompt: numbered in the TASK section, one response. */
export function buildDecomposedPrompt(goal: string, steps: readonly TaskStep[], context: string, outputFormat: string): string {
  const numbered = usableSteps(steps)
    .map((s, i) => `${i + 1}. ${[normalizeContent(s.title), normalizeContent(s.instruction)].filter((t) => t !== "").join(": ")}`)
    .join("\n");
  const task = [normalizeContent(goal), numbered === "" ? "" : `Work through these steps in order:\n${numbered}`].filter((t) => t !== "").join("\n\n");
  return buildPrompt({ task, context, outputFormat });
}
// #endregion

// #region multi-call-plan
/** The same steps as separate calls. Each call sees the goal and the previous call's output, never the whole conversation. */
export function planMultiCall(goal: string, steps: readonly TaskStep[]): PlannedCall[] {
  const usable = usableSteps(steps);
  return usable.map((s, i) => ({
    number: i + 1,
    title: normalizeContent(s.title) || `Step ${i + 1}`,
    inputs: i === 0 ? [`Goal: ${normalizeContent(goal)}`] : [`Goal: ${normalizeContent(goal)}`, `Output of call ${i}: ${normalizeContent(usable[i - 1]?.title ?? "") || `step ${i}`}`],
    instruction: normalizeContent(s.instruction),
    checkpoint: i === usable.length - 1 ? "Validate the final artifact before using it." : `Validate call ${i + 1}'s output before passing it on.`,
  }));
}
// #endregion
