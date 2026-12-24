/**
 * Runs a chain plan (chain-plan.ts) with async/await. The executor never reaches a model on its own:
 * every model request goes through an injected `ModelFn`. Tests and lessons inject a scripted mock
 * (mock-model.ts); a later milestone can inject a real service without changing this file.
 */
import { selectRoute, validateChain, type CallStep, type ChainStep } from "./chain-plan";
import { buildCorrectionRequest, type ValidationResult } from "./verify";

// #region async-chain-types
export interface ModelRequest {
  readonly stepId: string;
  readonly prompt: string;
}

/** The only way the executor reaches a model. It must honour `signal` and reject when it aborts. */
export type ModelFn = (request: ModelRequest, signal: AbortSignal) => Promise<string>;

export interface ChainHandlers {
  readonly model: ModelFn;
  /** Builds the prompt for a call step from the text flowing into it. */
  readonly prompt: (step: CallStep, input: string) => string;
  /** Picks a branch label for routes decided by application code. */
  readonly decide?: (routeId: string, input: string) => string;
  /** Checks for refine steps, by the name in `RefineStep.check`. */
  readonly checks?: Readonly<Record<string, (output: string) => ValidationResult>>;
}

export type ChainErrorCode = "invalid-plan" | "missing-handler" | "handler-failed" | "aborted" | "model-failed" | "no-route" | "exhausted";

/** Every failure is a ChainError with a code and the step it happened in; the original error is `cause`. */
export class ChainError extends Error {
  readonly code: ChainErrorCode;
  readonly stepId: string;

  constructor(code: ChainErrorCode, stepId: string, message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = "ChainError";
    this.code = code;
    this.stepId = stepId;
  }
}

export interface TraceEntry {
  readonly stepId: string;
  readonly event: "call" | "route" | "accepted" | "rejected";
  readonly detail: string;
}

export interface ChainRun {
  readonly output: string;
  /** Model requests actually started (a cancelled run counts the ones that began). */
  readonly calls: number;
  /** In the order events happened; parallel branches interleave. */
  readonly trace: readonly TraceEntry[];
}
// #endregion

// #region run-chain
interface RunState {
  calls: number;
  readonly trace: TraceEntry[];
}

/**
 * Runs a caller-supplied handler (prompt, decide or check). Whatever it throws becomes a ChainError
 * with code "handler-failed", the step id and the original error as `cause`, so callers only ever see
 * ChainErrors.
 */
function callHandler<T>(stepId: string, name: string, handler: () => T): T {
  try {
    return handler();
  } catch (error) {
    throw new ChainError("handler-failed", stepId, `The ${name} handler threw an error.`, error);
  }
}

function throwIfAborted(signal: AbortSignal, stepId: string): void {
  if (signal.aborted) throw new ChainError("aborted", stepId, "The run was cancelled.", signal.reason);
}

/** Parallel outputs combined in branch order (not finishing order), each under its step id. */
export function combineOutputs(ids: readonly string[], outputs: readonly string[]): string {
  return ids.map((id, i) => `[${id}]\n${outputs[i] ?? ""}`).join("\n\n");
}

async function callModel(step: CallStep, input: string, h: ChainHandlers, signal: AbortSignal, run: RunState): Promise<string> {
  throwIfAborted(signal, step.id);
  // Built before the request starts, so a failing prompt handler is not reported as a model failure.
  const prompt = callHandler(step.id, "prompt", () => h.prompt(step, input));
  run.calls += 1;
  run.trace.push({ stepId: step.id, event: "call", detail: step.label });
  try {
    return await h.model({ stepId: step.id, prompt }, signal);
  } catch (error) {
    if (signal.aborted) throw new ChainError("aborted", step.id, "The run was cancelled.", error);
    throw new ChainError("model-failed", step.id, `"${step.label}" failed.`, error);
  }
}

async function runParallel(branches: readonly ChainStep[], input: string, h: ChainHandlers, signal: AbortSignal, run: RunState): Promise<string[]> {
  // One controller for the group: the first failure cancels the siblings that are still running.
  const group = new AbortController();
  const forward = () => group.abort(signal.reason);
  signal.addEventListener("abort", forward, { once: true });
  try {
    return await Promise.all(
      branches.map((branch) =>
        runStep(branch, input, h, group.signal, run).catch((error: unknown) => {
          group.abort(error);
          throw error;
        }),
      ),
    );
  } finally {
    signal.removeEventListener("abort", forward);
  }
}

async function runStep(step: ChainStep, input: string, h: ChainHandlers, signal: AbortSignal, run: RunState): Promise<string> {
  throwIfAborted(signal, step.id);
  switch (step.kind) {
    case "call":
      return callModel(step, input, h, signal, run);
    case "sequence": {
      let current = input;
      for (const next of step.steps) current = await runStep(next, current, h, signal, run);
      return current;
    }
    case "parallel": {
      const outputs = await runParallel(step.branches, input, h, signal, run);
      return combineOutputs(step.branches.map((b) => b.id), outputs);
    }
    case "route": {
      let label: string;
      if (step.decidedBy.kind === "call") label = await callModel(step.decidedBy, input, h, signal, run);
      else if (h.decide) {
        // Called on the handlers object, so a handler written as a method can still use `this`.
        const decide = h.decide;
        label = callHandler(step.id, "decide", () => decide.call(h, step.id, input));
      }
      else throw new ChainError("missing-handler", step.id, "This route is decided by code, but no decide handler was given.");
      const chosen = selectRoute(step, label)?.step ?? step.fallback;
      if (!chosen) throw new ChainError("no-route", step.id, `No branch matches "${label.trim()}" and there is no fallback.`);
      run.trace.push({ stepId: step.id, event: "route", detail: `"${label.trim()}" → ${chosen.id}` });
      return runStep(chosen, input, h, signal, run);
    }
    case "refine": {
      const checks = h.checks;
      const check = checks && Object.hasOwn(checks, step.check) ? checks[step.check] : undefined;
      if (!check) throw new ChainError("missing-handler", step.id, `No check named "${step.check}" was given.`);
      let current = input;
      // maxAttempts counts total attempts, the first included; validateChain has already bounded it.
      for (let attempt = 1; attempt <= step.maxAttempts; attempt += 1) {
        const output = await runStep(step.body, current, h, signal, run);
        const result = callHandler(step.id, "check", () => check.call(checks, output));
        run.trace.push({ stepId: step.id, event: result.valid ? "accepted" : "rejected", detail: `attempt ${attempt} of ${step.maxAttempts}` });
        if (result.valid) return output;
        current = `${input}\n\n${buildCorrectionRequest(result.errors)}`;
      }
      throw new ChainError("exhausted", step.id, `No attempt passed "${step.check}" within ${step.maxAttempts} attempts.`);
    }
  }
}

/**
 * Validates the plan, then runs it. Sequence: each step receives the previous output. Parallel:
 * branches start together with Promise.all and receive the same input. Route: a classifier call or
 * the decide handler picks a label. Refine: the body runs until the check passes or the limit is
 * reached, and each retry receives the check's errors. Errors propagate as ChainError.
 */
export async function runChain(root: ChainStep, input: string, handlers: ChainHandlers, signal: AbortSignal = new AbortController().signal): Promise<ChainRun> {
  const [problem] = validateChain(root).filter((issue) => issue.severity === "error");
  if (problem) throw new ChainError("invalid-plan", problem.id, problem.message);
  const run: RunState = { calls: 0, trace: [] };
  const output = await runStep(root, input, handlers, signal, run);
  return { output, calls: run.calls, trace: run.trace };
}
// #endregion
