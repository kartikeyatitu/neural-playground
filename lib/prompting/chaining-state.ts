/**
 * State of Explorer H (prompt chaining): one pure reducer and derived views for the workflow,
 * latency, routing and refinement parts. Nothing runs a model: stage outputs are hand-written, checks
 * are real code, and durations are hypothetical numbers typed by the learner.
 */
import {
  REFINE_DURATIONS,
  REFINE_SCENARIOS,
  SQL_FORBIDDEN_COLUMNS,
  SQL_STAGE_DETAILS,
  SQL_WORKFLOW,
  WEEKLY_WORKFLOW,
  type RefineScenarioId,
} from "../../content/prompt-engineering/reasoning-chaining-presets";
import { SHADOWED_TICKET_RULE, TICKET_RULES, TICKET_TASK } from "../../content/prompt-engineering/techniques-presets";
import { MAX_REFINE_ATTEMPTS, countCalls, hypotheticalLatency, type ChainStep, type RouteStep } from "./chain-plan";
import { evaluateRules, findRuleIssues, formatRules, type DecisionRule } from "./decision-rules";
import { moveItem, positionOf, removeItem } from "./list-ops";
import { buildPrompt } from "./prompt-builder";
import { runGenerateVerify, validateReadOnlySql, type ValidationResult } from "./verify";
import { scheduleWorkflow, stageLevels, validateWorkflow, type WorkflowStage } from "./workflow";

// #region chaining-state
export const CHAINING_PARTS = [
  { id: "workflow", label: "H1 · Workflow" },
  { id: "latency", label: "H2 · Latency" },
  { id: "routing", label: "H3 · Routing" },
  { id: "refinement", label: "H4 · Refinement" },
] as const;
export type ChainingPart = (typeof CHAINING_PARTS)[number]["id"];

export type WorkflowId = "sql" | "weekly";
export const WORKFLOWS: readonly { readonly id: WorkflowId; readonly label: string; readonly stages: readonly WorkflowStage[] }[] = [
  { id: "sql", label: "SQL: plan, generate, review, validate", stages: SQL_WORKFLOW },
  { id: "weekly", label: "Weekly academy report", stages: WEEKLY_WORKFLOW },
];

export interface ChainingState {
  readonly selectedStage: string;
  /** The Generator's illustrative output, editable so the Validator's real check can be explored. */
  readonly generatorOutput: string;
  readonly workflowId: WorkflowId;
  /** Hypothetical durations as typed, by stage id; parsed and validated in the view. */
  readonly durations: readonly { readonly id: string; readonly text: string }[];
  readonly ticket: string;
  readonly rules: readonly DecisionRule[];
  readonly router: "code" | "model";
  readonly refineScenario: RefineScenarioId;
  /** Total attempts, the first one included. */
  readonly maxAttempts: number;
  readonly announcement: string;
}

export type ChainingAction =
  | { type: "selectStage"; id: string }
  | { type: "generatorOutput"; text: string }
  | { type: "workflow"; id: WorkflowId }
  | { type: "duration"; id: string; text: string }
  | { type: "resetDurations" }
  | { type: "ticket"; text: string }
  | { type: "moveRule"; id: string; direction: -1 | 1 }
  | { type: "removeRule"; id: string }
  | { type: "addShadowedRule" }
  | { type: "resetRules" }
  | { type: "router"; router: "code" | "model" }
  | { type: "refineScenario"; id: RefineScenarioId }
  | { type: "maxAttempts"; value: number };
// #endregion

// #region chaining-reducer
const DEFAULT_DURATIONS = [...SQL_WORKFLOW, ...WEEKLY_WORKFLOW].map((s) => ({ id: s.id, text: String(s.hypotheticalMs) }));
const SQL_GENERATOR_OUTPUT = SQL_STAGE_DETAILS.find((d) => d.id === "generate")?.illustrativeOutput ?? "";

export function initialChainingState(): ChainingState {
  return {
    selectedStage: "plan",
    generatorOutput: SQL_GENERATOR_OUTPUT,
    workflowId: "sql",
    durations: DEFAULT_DURATIONS,
    ticket: TICKET_TASK.query,
    rules: TICKET_RULES.rules,
    router: "code",
    refineScenario: "fixed-after-feedback",
    maxAttempts: 3,
    announcement: "",
  };
}

export function chainingReducer(state: ChainingState, action: ChainingAction): ChainingState {
  switch (action.type) {
    case "selectStage":
      return { ...state, selectedStage: action.id, announcement: "" };
    case "generatorOutput":
      return { ...state, generatorOutput: action.text, announcement: "" };
    case "workflow":
      return { ...state, workflowId: action.id, announcement: "" };
    case "duration":
      return { ...state, durations: state.durations.map((d) => (d.id === action.id ? { ...d, text: action.text } : d)), announcement: "" };
    case "resetDurations":
      return { ...state, durations: DEFAULT_DURATIONS, announcement: "Durations restored." };
    case "ticket":
      return { ...state, ticket: action.text, announcement: "" };
    case "moveRule": {
      const rules = moveItem(state.rules, action.id, action.direction);
      const from = positionOf(state.rules, action.id);
      const to = positionOf(rules, action.id);
      return { ...state, rules, announcement: from === to ? `Rule ${from} cannot move further.` : `Rule ${from} moved to position ${to} of ${rules.length}.` };
    }
    case "removeRule": {
      const rules = removeItem(state.rules, action.id);
      return { ...state, rules, announcement: `Rule ${positionOf(state.rules, action.id)} removed. ${rules.length} left.` };
    }
    case "addShadowedRule":
      return state.rules.some((r) => r.id === SHADOWED_TICKET_RULE.id) ? state : { ...state, rules: [...state.rules, SHADOWED_TICKET_RULE], announcement: `Rule ${state.rules.length + 1} added.` };
    case "resetRules":
      return { ...state, rules: TICKET_RULES.rules, announcement: "Rules restored." };
    case "router":
      return { ...state, router: action.router, announcement: "" };
    case "refineScenario":
      return { ...state, refineScenario: action.id, announcement: "" };
    case "maxAttempts":
      // Out-of-range values are ignored rather than clamped, so the state never holds an invalid limit.
      return Number.isInteger(action.value) && action.value >= 1 && action.value <= MAX_REFINE_ATTEMPTS ? { ...state, maxAttempts: action.value } : state;
  }
}
// #endregion

// #region stage-checks
/** Planner check: JSON with a non-empty `columns` array of strings and a `filter` string, no private columns. */
export function checkPlan(text: string, forbidden: readonly string[]): ValidationResult {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return { valid: false, errors: ["The plan is not valid JSON."] };
  }
  if (typeof value !== "object" || value === null || Array.isArray(value)) return { valid: false, errors: ["The plan must be a JSON object."] };
  const columns: unknown = "columns" in value ? value.columns : undefined;
  const filter: unknown = "filter" in value ? value.filter : undefined;
  const errors: string[] = [];
  if (!Array.isArray(columns) || columns.length === 0 || !columns.every((c) => typeof c === "string")) errors.push("columns must be a non-empty list of names.");
  else for (const c of columns) if (forbidden.includes(String(c).toLowerCase())) errors.push(`The plan uses the private column ${String(c)}.`);
  if (typeof filter !== "string" || filter.trim() === "") errors.push("filter must be a non-empty string.");
  return { valid: errors.length === 0, errors };
}

/** Reviewer check: the first line is exactly APPROVE or REJECT. */
export function checkVerdict(text: string): ValidationResult & { readonly verdict: "APPROVE" | "REJECT" | null } {
  const first = (text.split(/\r?\n/)[0] ?? "").trim();
  if (first === "APPROVE" || first === "REJECT") return { valid: true, errors: [], verdict: first };
  return { valid: false, errors: ["The first line must be exactly APPROVE or REJECT."], verdict: null };
}
// #endregion

// #region chaining-views
const MAX_DURATION_MS = 600_000;

/** Parses a typed duration: digits only, at most 600,000 ms. Anything else is NaN, which validation reports. */
export function parseDuration(text: string): number {
  const t = text.trim();
  return /^\d+$/.test(t) && Number(t) <= MAX_DURATION_MS ? Number(t) : Number.NaN;
}

export function deriveWorkflowView(state: ChainingState) {
  const details = SQL_STAGE_DETAILS.map((d) => {
    const stage = SQL_WORKFLOW.find((s) => s.id === d.id);
    const output = d.id === "generate" ? state.generatorOutput : d.illustrativeOutput;
    const prompt = d.prompt ? buildPrompt(d.prompt) : null;
    const check =
      d.id === "plan" ? checkPlan(output, SQL_FORBIDDEN_COLUMNS) : d.id === "review" ? checkVerdict(output) : d.id === "validate" ? validateReadOnlySql(state.generatorOutput, SQL_FORBIDDEN_COLUMNS) : null;
    return { ...d, label: stage?.label ?? d.id, kind: stage?.kind ?? "model", dependsOn: stage?.dependsOn ?? [], prompt, output, check };
  });
  return { stages: SQL_WORKFLOW, levels: stageLevels(SQL_WORKFLOW), details, selected: details.find((d) => d.id === state.selectedStage) ?? details[0] };
}

export function deriveLatencyView(state: ChainingState) {
  const workflow = WORKFLOWS.find((w) => w.id === state.workflowId) ?? WORKFLOWS[0];
  const base = workflow?.stages ?? [];
  const stages = base.map((s) => ({ ...s, hypotheticalMs: parseDuration(state.durations.find((d) => d.id === s.id)?.text ?? "") }));
  const issues = validateWorkflow(stages).map((i) => (i.code === "invalid-duration" ? { ...i, message: `${stages.find((s) => s.id === i.stageId)?.label ?? i.stageId}: enter whole milliseconds from 0 to ${MAX_DURATION_MS.toLocaleString("en-US")}.` } : i));
  return {
    workflow,
    stages,
    levels: stageLevels(stages),
    issues,
    schedule: issues.length === 0 ? scheduleWorkflow(stages) : null,
    texts: base.map((s) => ({ id: s.id, label: s.label, kind: s.kind, text: state.durations.find((d) => d.id === s.id)?.text ?? "" })),
  };
}

const ROUTE_MS = { classifier: 600, branch: 1000 } as const;

export function deriveRoutingView(state: ChainingState) {
  const ruleSet = { rules: state.rules, fallback: TICKET_RULES.fallback };
  const decision = evaluateRules(ruleSet, state.ticket);
  const labels = state.rules.map((r) => r.label).filter((label, i, all) => all.indexOf(label) === i);
  const route: RouteStep = {
    kind: "route",
    id: "ticket-route",
    decidedBy: state.router === "code" ? { kind: "code", description: "evaluateRules (application code)" } : { kind: "call", id: "classify", label: "Classifier call", hypotheticalMs: ROUTE_MS.classifier },
    branches: labels.map((label) => ({ when: label, step: { kind: "call", id: `reply-${label}`, label: `Draft ${label} reply`, hypotheticalMs: ROUTE_MS.branch } })),
    fallback: null,
  };
  const thisTicket = (state.router === "model" ? 1 : 0) + (decision.source === "rule" ? 1 : 0);
  return {
    decision,
    labels,
    issues: findRuleIssues(ruleSet),
    calls: countCalls(route),
    latency: hypotheticalLatency(route),
    thisTicketCalls: thisTicket,
    classifierPrompt: buildPrompt({ task: "Classify the support ticket into exactly one category.", constraints: formatRules(ruleSet), context: `Ticket: ${state.ticket}`, outputFormat: `Return only the category: ${[...labels, TICKET_RULES.fallback].join(", ")}.` }),
    durations: ROUTE_MS,
  };
}

export function deriveRefinementView(state: ChainingState) {
  const scenario = REFINE_SCENARIOS.find((s) => s.id === state.refineScenario) ?? REFINE_SCENARIOS[0];
  const attempts = scenario?.attempts ?? [];
  const trace = runGenerateVerify(attempts.map((a) => a.sql), (sql) => validateReadOnlySql(sql, SQL_FORBIDDEN_COLUMNS), state.maxAttempts);
  const plan: ChainStep = {
    kind: "refine",
    id: "sql-refine",
    check: "validateReadOnlySql",
    maxAttempts: state.maxAttempts,
    body: { kind: "sequence", id: "attempt", steps: [{ kind: "call", id: "generate", label: "Generate SQL", hypotheticalMs: REFINE_DURATIONS.generate }, { kind: "call", id: "critique", label: "Critique", hypotheticalMs: REFINE_DURATIONS.critique }] },
  };
  return {
    scenario,
    trace,
    critiques: trace.attempts.map((a) => attempts[a.number - 1]?.critique ?? ""),
    calls: countCalls(plan),
    latency: hypotheticalLatency(plan),
    /** Two model calls (generate, critique) per attempt made; validation is code. */
    callsThisRun: trace.attempts.length * 2,
    msThisRun: trace.attempts.length * (REFINE_DURATIONS.generate + REFINE_DURATIONS.critique),
    availableCandidates: attempts.length,
  };
}
// #endregion
