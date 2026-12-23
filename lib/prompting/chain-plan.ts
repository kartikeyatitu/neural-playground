/**
 * Prompt-chain plans: typed descriptions of sequential, parallel, conditional and bounded-refinement
 * patterns, with validation, call counts and hypothetical latency. This is a description, not an
 * execution engine: nothing here runs a step or calls a model. Durations are hypothetical inputs
 * supplied by the caller, never measurements.
 */

// #region chain-types
/** One model request. `hypotheticalMs` is an assumed duration for teaching, not a measurement. */
export interface CallStep {
  readonly kind: "call";
  readonly id: string;
  readonly label: string;
  readonly hypotheticalMs: number;
}

/** Steps that run one after another; each may use the previous step's output. */
export interface SequenceStep {
  readonly kind: "sequence";
  readonly id: string;
  readonly steps: readonly ChainStep[];
}

/** Independent branches that can run at the same time; their outputs are combined afterwards. */
export interface ParallelStep {
  readonly kind: "parallel";
  readonly id: string;
  readonly branches: readonly ChainStep[];
}

/** Conditional routing: application code picks one branch by label; `fallback` handles anything else. */
export interface RouteStep {
  readonly kind: "route";
  readonly id: string;
  /** What decides the route. A classifier call counts as a request; a code check does not. */
  readonly decidedBy: CallStep | { readonly kind: "code"; readonly description: string };
  readonly branches: readonly { readonly when: string; readonly step: ChainStep }[];
  readonly fallback: ChainStep | null;
}

/**
 * Bounded refinement: run `body`, check it, and run it again on failure. `maxAttempts` counts
 * TOTAL attempts, the first one included: maxAttempts 3 means one attempt plus at most two retries.
 */
export interface RefineStep {
  readonly kind: "refine";
  readonly id: string;
  readonly body: ChainStep;
  readonly check: string;
  readonly maxAttempts: number;
}

/** A discriminated union: `switch (step.kind)` narrows to the matching interface. */
export type ChainStep = CallStep | SequenceStep | ParallelStep | RouteStep | RefineStep;

/** Upper bound for maxAttempts in this course, so a plan can never describe an unbounded loop. */
export const MAX_REFINE_ATTEMPTS = 5;
// #endregion

// #region chain-validation
export type ChainIssueCode = "duplicate-id" | "empty-sequence" | "empty-parallel" | "single-branch" | "no-routes" | "duplicate-route" | "invalid-attempts" | "invalid-duration";

export interface ChainIssue {
  readonly code: ChainIssueCode;
  readonly severity: "error" | "warning";
  readonly id: string;
  readonly message: string;
}

/** Every step in the plan, depth first, the decision call of a route included. */
export function allSteps(step: ChainStep): ChainStep[] {
  switch (step.kind) {
    case "call":
      return [step];
    case "sequence":
      return [step, ...step.steps.flatMap(allSteps)];
    case "parallel":
      return [step, ...step.branches.flatMap(allSteps)];
    case "route":
      return [step, ...(step.decidedBy.kind === "call" ? [step.decidedBy] : []), ...step.branches.flatMap((b) => allSteps(b.step)), ...(step.fallback ? allSteps(step.fallback) : [])];
    case "refine":
      return [step, ...allSteps(step.body)];
  }
}

/**
 * Errors: repeated ids, empty sequences or parallel groups, routes with no branches or repeated
 * labels, attempt limits that are not whole numbers from 1 to MAX_REFINE_ATTEMPTS, and durations
 * that are negative or not finite. Warning: a parallel group with one branch (nothing runs alongside).
 */
export function validateChain(root: ChainStep): ChainIssue[] {
  const issues: ChainIssue[] = [];
  const steps = allSteps(root);
  steps.forEach((step, i) => {
    if (steps.findIndex((s) => s.id === step.id) < i) issues.push({ code: "duplicate-id", severity: "error", id: step.id, message: `The id "${step.id}" is used more than once.` });
    switch (step.kind) {
      case "call":
        if (!Number.isFinite(step.hypotheticalMs) || step.hypotheticalMs < 0) issues.push({ code: "invalid-duration", severity: "error", id: step.id, message: `"${step.label}" needs a duration of 0 ms or more.` });
        break;
      case "sequence":
        if (step.steps.length === 0) issues.push({ code: "empty-sequence", severity: "error", id: step.id, message: "A sequence has no steps." });
        break;
      case "parallel":
        if (step.branches.length === 0) issues.push({ code: "empty-parallel", severity: "error", id: step.id, message: "A parallel group has no branches." });
        else if (step.branches.length === 1) issues.push({ code: "single-branch", severity: "warning", id: step.id, message: "A parallel group with one branch runs nothing alongside it." });
        break;
      case "route": {
        if (step.branches.length === 0) issues.push({ code: "no-routes", severity: "error", id: step.id, message: "A route has no branches." });
        const labels = step.branches.map((b) => b.when.trim().toLowerCase());
        labels.forEach((label, j) => {
          if (labels.indexOf(label) < j) issues.push({ code: "duplicate-route", severity: "error", id: step.id, message: `The route label "${step.branches[j]?.when ?? label}" appears twice; only the first could ever be chosen.` });
        });
        break;
      }
      case "refine":
        if (!Number.isInteger(step.maxAttempts) || step.maxAttempts < 1 || step.maxAttempts > MAX_REFINE_ATTEMPTS)
          issues.push({ code: "invalid-attempts", severity: "error", id: step.id, message: `maxAttempts must be a whole number from 1 to ${MAX_REFINE_ATTEMPTS} (total attempts, first included).` });
        break;
    }
  });
  return issues.sort((a, b) => (a.severity === b.severity ? 0 : a.severity === "error" ? -1 : 1));
}
// #endregion

// #region chain-cost
/** A best case and a worst case. */
export interface Range {
  readonly min: number;
  readonly max: number;
}

const add = (a: Range, b: Range): Range => ({ min: a.min + b.min, max: a.max + b.max });
const ZERO: Range = { min: 0, max: 0 };

/** The possible outcomes of a route: each branch, plus the fallback (or nothing) for other labels. */
function routeOptions(step: RouteStep, measure: (s: ChainStep) => Range): Range[] {
  return [...step.branches.map((b) => measure(b.step)), step.fallback ? measure(step.fallback) : ZERO];
}

/**
 * Number of model requests. Sequence and parallel: the sum of their parts (parallel saves time, not
 * requests). Route: the decision call, if any, plus the cheapest or dearest option. Refine: the body
 * once when the first attempt passes, maxAttempts times when every attempt fails.
 */
export function countCalls(step: ChainStep): Range {
  switch (step.kind) {
    case "call":
      return { min: 1, max: 1 };
    case "sequence":
      return step.steps.map(countCalls).reduce(add, ZERO);
    case "parallel":
      return step.branches.map(countCalls).reduce(add, ZERO);
    case "route": {
      const options = routeOptions(step, countCalls);
      const decision = step.decidedBy.kind === "call" ? 1 : 0;
      return { min: decision + Math.min(...options.map((o) => o.min)), max: decision + Math.max(...options.map((o) => o.max)) };
    }
    case "refine": {
      const body = countCalls(step.body);
      return { min: body.min, max: body.max * step.maxAttempts };
    }
  }
}

/**
 * Hypothetical end-to-end time from the assumed durations. Sequence: the sum. Parallel: the slowest
 * branch, assuming the branches really are independent and run concurrently. Route and refine as for
 * countCalls. Application code (checks, routing) is treated as taking no time.
 */
export function hypotheticalLatency(step: ChainStep): Range {
  switch (step.kind) {
    case "call":
      return { min: step.hypotheticalMs, max: step.hypotheticalMs };
    case "sequence":
      return step.steps.map(hypotheticalLatency).reduce(add, ZERO);
    case "parallel": {
      const branches = step.branches.map(hypotheticalLatency);
      return branches.length === 0 ? ZERO : { min: Math.max(...branches.map((b) => b.min)), max: Math.max(...branches.map((b) => b.max)) };
    }
    case "route": {
      const options = routeOptions(step, hypotheticalLatency);
      const decision = step.decidedBy.kind === "call" ? step.decidedBy.hypotheticalMs : 0;
      return { min: decision + Math.min(...options.map((o) => o.min)), max: decision + Math.max(...options.map((o) => o.max)) };
    }
    case "refine": {
      const body = hypotheticalLatency(step.body);
      return { min: body.min, max: body.max * step.maxAttempts };
    }
  }
}

/** Route selection by exact label (trimmed, case-insensitive); null means the fallback applies. */
export function selectRoute(step: RouteStep, label: string): { readonly when: string; readonly step: ChainStep } | null {
  const wanted = label.trim().toLowerCase();
  return step.branches.find((b) => b.when.trim().toLowerCase() === wanted) ?? null;
}
// #endregion
