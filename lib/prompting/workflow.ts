/**
 * Workflows as dependency graphs: each stage lists the stages whose output it needs. From that,
 * code computes when each stage could start if independent stages ran at the same time, and compares
 * it with running every stage one after another. Durations are hypothetical inputs, not measurements.
 * Nothing here runs a stage or calls a model.
 */

// #region workflow-types
/** "model": a request to a model. "code": deterministic application code (validation, routing). */
export type StageKind = "model" | "code";

export interface WorkflowStage {
  readonly id: string;
  readonly label: string;
  readonly kind: StageKind;
  /** Stages whose output this one needs. They must appear earlier in the list. */
  readonly dependsOn: readonly string[];
  /** An assumed duration in milliseconds, for teaching; never a measurement. */
  readonly hypotheticalMs: number;
}
// #endregion

// #region workflow-validation
export type WorkflowIssueCode = "empty" | "duplicate-id" | "unknown-dependency" | "self-dependency" | "forward-dependency" | "invalid-duration";

export interface WorkflowIssue {
  readonly code: WorkflowIssueCode;
  readonly stageId: string;
  readonly message: string;
}

/**
 * Requiring every dependency to be listed earlier makes cycles impossible: the list order is already
 * a valid execution order (a topological order), so scheduling needs only one pass.
 */
export function validateWorkflow(stages: readonly WorkflowStage[]): WorkflowIssue[] {
  if (stages.length === 0) return [{ code: "empty", stageId: "", message: "The workflow has no stages." }];
  const issues: WorkflowIssue[] = [];
  stages.forEach((stage, i) => {
    if (stages.findIndex((s) => s.id === stage.id) < i) issues.push({ code: "duplicate-id", stageId: stage.id, message: `The id "${stage.id}" is used more than once.` });
    if (!Number.isFinite(stage.hypotheticalMs) || stage.hypotheticalMs < 0) issues.push({ code: "invalid-duration", stageId: stage.id, message: `${stage.label}: the duration must be a number of milliseconds, 0 or more.` });
    for (const dep of stage.dependsOn) {
      const at = stages.findIndex((s) => s.id === dep);
      if (dep === stage.id) issues.push({ code: "self-dependency", stageId: stage.id, message: `${stage.label} depends on itself.` });
      else if (at === -1) issues.push({ code: "unknown-dependency", stageId: stage.id, message: `${stage.label} depends on "${dep}", which does not exist.` });
      else if (at > i) issues.push({ code: "forward-dependency", stageId: stage.id, message: `${stage.label} depends on a stage listed after it.` });
    }
  });
  return issues;
}
// #endregion

// #region schedule-workflow
export interface ScheduledStage {
  readonly id: string;
  readonly start: number;
  readonly end: number;
}

export interface WorkflowSchedule {
  /** Every stage one after another: the sum of all durations. */
  readonly sequentialMs: number;
  /** Independent stages at the same time: the end of the longest dependency chain. */
  readonly parallelMs: number;
  /** Start and end of each stage when independent stages run concurrently. */
  readonly parallel: readonly ScheduledStage[];
  /** Start and end of each stage when stages run one at a time, in list order. */
  readonly sequential: readonly ScheduledStage[];
  /** The stages on the longest chain, first to last; shortening any other stage does not help. */
  readonly criticalPath: readonly string[];
  readonly modelCalls: number;
  readonly codeStages: number;
}

/**
 * One pass in list order: a stage starts when its last dependency ends (or at 0). O(S · D) time for
 * S stages with D dependencies in total (each dependency is found by a linear search), O(S) space.
 * Call only on a workflow `validateWorkflow` accepts.
 */
export function scheduleWorkflow(stages: readonly WorkflowStage[]): WorkflowSchedule {
  const parallel: ScheduledStage[] = [];
  for (const stage of stages) {
    const start = Math.max(0, ...stage.dependsOn.map((dep) => parallel.find((s) => s.id === dep)?.end ?? 0));
    parallel.push({ id: stage.id, start, end: start + stage.hypotheticalMs });
  }
  const sequential: ScheduledStage[] = [];
  let clock = 0;
  for (const stage of stages) {
    sequential.push({ id: stage.id, start: clock, end: clock + stage.hypotheticalMs });
    clock += stage.hypotheticalMs;
  }
  const parallelMs = Math.max(0, ...parallel.map((s) => s.end));
  // Walk back from the stage that finishes last, through the dependency that ends exactly when it starts.
  const criticalPath: string[] = [];
  let current = [...parallel].reverse().find((s) => s.end === parallelMs);
  while (current) {
    criticalPath.unshift(current.id);
    const { id, start } = current;
    const deps = stages.find((s) => s.id === id)?.dependsOn ?? [];
    current = parallel.find((s) => deps.includes(s.id) && s.end === start && start > 0);
  }
  return {
    sequentialMs: clock,
    parallelMs,
    parallel,
    sequential,
    criticalPath,
    modelCalls: stages.filter((s) => s.kind === "model").length,
    codeStages: stages.filter((s) => s.kind === "code").length,
  };
}

/** Depth of each stage in the graph (0 for stages with no dependencies), used to lay out diagrams. */
export function stageLevels(stages: readonly WorkflowStage[]): { readonly id: string; readonly level: number }[] {
  const levels: { id: string; level: number }[] = [];
  for (const stage of stages) {
    const level = Math.max(-1, ...stage.dependsOn.map((dep) => levels.find((l) => l.id === dep)?.level ?? -1)) + 1;
    levels.push({ id: stage.id, level });
  }
  return levels;
}
// #endregion
