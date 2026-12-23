/**
 * Example data for Explorers G (reasoning and self-consistency) and H (prompt chaining). Every
 * "response", "output" and "critique" here is written by hand to illustrate a technique; none was
 * produced by a model. Durations are hypothetical teaching values, not measurements.
 */
import type { AcademyDraft } from "../../lib/prompting/academy";
import type { WorkflowStage } from "../../lib/prompting/workflow";

// ── G. Sports academy finances ──────────────────────────────────────────────

/** Defaults: revenue 48 × 120 = 5760, expenses 4850, monthly profit 910, annual profit 10920. */
export const ACADEMY_DEFAULT_DRAFT: AcademyDraft = { students: "48", monthlyFee: "120", coachingExpenses: "2400", rent: "1800", otherExpenses: "650" };

export const ACADEMY_INSTRUCTION = "You help the owner of a youth football academy understand the academy's finances.";

/** A worked example for few-shot CoT, about a different academy so it does not give the answer away. */
export const FINANCE_WORKED_EXAMPLE = {
  question: "A swimming club has 30 members paying 80 per month. Monthly costs are coaching 1200, pool hire 900 and other expenses 150. What is the annual profit?",
  working: "Revenue: 30 × 80 = 2400\nExpenses: 1200 + 900 + 150 = 2250\nProfit: 2400 - 2250 = 150\nAnnual: 150 × 12 = 1800",
  answer: "1800",
};

/** Hand-written responses to the default question. Each shows a different kind of outcome. */
export const RESPONSES = {
  correct: "Revenue: 48 × 120 = 5760\nExpenses: 2400 + 1800 + 650 = 4850\nProfit: 5760 - 4850 = 910\nAnnual: 910 × 12 = 10920\nAnswer: 10920",
  formatted: "Monthly revenue is 48 × 120 = 5760 and costs are 2400 + 1800 + 650 = 4850.\nAnnual: (5760 - 4850) × 12 = 10920\nAnswer: 10,920",
  additionError: "Revenue: 48 × 120 = 5760\nExpenses: 2400 + 1800 + 650 = 4750\nProfit: 5760 - 4750 = 1010\nAnnual: 1010 × 12 = 12120\nAnswer: 12120",
  additionErrorShort: "Expenses: 4750\nProfit: 5760 - 4750 = 1010\nAnnual: 1010 × 12 = 12120\nAnswer: 12120",
  wrongSource: "Revenue: 48 × 110 = 5280\nExpenses: 2400 + 1800 + 650 = 4850\nProfit: 5280 - 4850 = 430\nAnnual: 430 × 12 = 5160\nAnswer: 5160",
  monthlyOnly: "Revenue: 48 × 120 = 5760\nExpenses: 2400 + 1800 + 650 = 4850\nProfit: 5760 - 4850 = 910\nAnswer: 910",
  noAnswerLine: "The academy should make roughly eleven thousand a year.",
  twoAnswers: "Answer: 10920\nOn reflection the expenses are 4750.\nAnswer: 12120",
} as const;

export type ResponseKey = keyof typeof RESPONSES;

export type VoteScenarioId = "majority" | "plurality" | "tie" | "none" | "wrong-majority";

export const VOTE_SCENARIOS: readonly { readonly id: VoteScenarioId; readonly label: string; readonly responses: readonly ResponseKey[] }[] = [
  { id: "majority", label: "Strict majority", responses: ["correct", "formatted", "additionError", "noAnswerLine", "correct"] },
  { id: "plurality", label: "Plurality only", responses: ["correct", "additionError", "wrongSource", "noAnswerLine", "formatted"] },
  { id: "tie", label: "Tie", responses: ["correct", "additionError", "formatted", "additionErrorShort"] },
  { id: "none", label: "No valid answers", responses: ["noAnswerLine", "twoAnswers"] },
  { id: "wrong-majority", label: "Majority on a wrong answer", responses: ["additionError", "additionErrorShort", "correct"] },
];

export type CalculationExampleId = "correct" | "incorrect" | "malformed" | "division-by-zero" | "wrong-source";

/** Working for the arithmetic checker, one example per kind of outcome. */
export const CALCULATION_EXAMPLES: readonly { readonly id: CalculationExampleId; readonly label: string; readonly text: string }[] = [
  { id: "correct", label: "Correct arithmetic", text: RESPONSES.correct },
  { id: "incorrect", label: "Incorrect arithmetic", text: RESPONSES.additionError },
  { id: "malformed", label: "Malformed expression", text: "Revenue: 48 × 120 = 5760\nExpenses: 2400 + + 1800 = 4200\nAnswer: 1560" },
  { id: "division-by-zero", label: "Division by zero", text: "Revenue: 48 × 120 = 5760\nRevenue per coach: 5760 / 0 = 0\nAnswer: 0" },
  { id: "wrong-source", label: "Correct arithmetic, wrong source value", text: RESPONSES.wrongSource },
];

// ── H. Prompt chaining ──────────────────────────────────────────────────────

export const SQL_QUESTION = "List everyone in the Engineering department for the public team directory.";
export const SQL_SCHEMA = "Table: employees(id, name, department, salary, phone). salary and phone are private.";
export const SQL_FORBIDDEN_COLUMNS = ["salary", "phone"] as const;

/** What each stage of the SQL workflow receives, does and must satisfy. Outputs are hand-written. */
export interface StageDetail {
  readonly id: string;
  readonly input: string;
  /** Prompt parts for model stages (built with buildPrompt); null for application-code stages. */
  readonly prompt: { readonly task: string; readonly context: string; readonly outputFormat: string } | null;
  readonly illustrativeOutput: string;
  readonly validation: string;
  readonly failure: string;
}

export const SQL_WORKFLOW: readonly WorkflowStage[] = [
  { id: "plan", label: "Planner", kind: "model", dependsOn: [], hypotheticalMs: 1200 },
  { id: "generate", label: "Generator", kind: "model", dependsOn: ["plan"], hypotheticalMs: 1500 },
  { id: "review", label: "Reviewer", kind: "model", dependsOn: ["plan", "generate"], hypotheticalMs: 1100 },
  { id: "validate", label: "Validator", kind: "code", dependsOn: ["generate"], hypotheticalMs: 5 },
];

export const SQL_STAGE_DETAILS: readonly StageDetail[] = [
  {
    id: "plan",
    input: "The question and the table schema.",
    prompt: { task: "Plan a read-only SQL query that answers the question. Do not write the SQL yet.", context: `Question: ${SQL_QUESTION}\n${SQL_SCHEMA}`, outputFormat: 'JSON only: {"columns": [column names], "filter": "SQL condition"}' },
    illustrativeOutput: '{"columns": ["id", "name", "department"], "filter": "department = \'Engineering\'"}',
    validation: "Code parses the JSON, requires a non-empty columns list and a filter, and rejects private columns.",
    failure: "Invalid JSON or a private column: retry the plan with the errors, or stop.",
  },
  {
    id: "generate",
    input: "The checked plan from the Planner.",
    prompt: { task: "Write one SQL SELECT statement that follows the plan exactly.", context: "Plan: {planner output}", outputFormat: "Return only SQL." },
    illustrativeOutput: "SELECT id, name, department FROM employees WHERE department = 'Engineering';",
    validation: "Checked by the Validator stage.",
    failure: "Feeds the Validator; a rejected query is regenerated within the attempt limit.",
  },
  {
    id: "review",
    input: "The plan and the generated SQL.",
    prompt: { task: "Review the SQL against the plan. Reply APPROVE or REJECT, then one sentence why.", context: "Plan: {planner output}\nSQL: {generator output}", outputFormat: "APPROVE or REJECT on the first line, then one sentence." },
    illustrativeOutput: "APPROVE\nThe query selects exactly the planned columns and filter.",
    validation: "Code requires the first line to be exactly APPROVE or REJECT.",
    failure: "REJECT or an unreadable verdict: regenerate the SQL with the reviewer's sentence as feedback.",
  },
  {
    id: "validate",
    input: "The generated SQL.",
    prompt: null,
    illustrativeOutput: "(computed below from the Generator's output)",
    validation: "One SELECT or WITH statement; no write keywords; no SELECT *; no salary or phone column.",
    failure: "Any error: the query is never run; the errors become the correction request.",
  },
];

export const WEEKLY_WORKFLOW: readonly WorkflowStage[] = [
  { id: "attendance", label: "Summarise attendance", kind: "model", dependsOn: [], hypotheticalMs: 1200 },
  { id: "injuries", label: "Summarise injury notes", kind: "model", dependsOn: [], hypotheticalMs: 900 },
  { id: "fixtures", label: "Summarise fixtures", kind: "model", dependsOn: [], hypotheticalMs: 1500 },
  { id: "check-summaries", label: "Check summaries", kind: "code", dependsOn: ["attendance", "injuries", "fixtures"], hypotheticalMs: 5 },
  { id: "combine", label: "Combine weekly report", kind: "model", dependsOn: ["check-summaries"], hypotheticalMs: 800 },
];

export type RefineScenarioId = "first-try" | "fixed-after-feedback" | "exhausted";

/** Hand-written generator outputs and reviewer critiques for each attempt. Validation is real code. */
export const REFINE_SCENARIOS: readonly { readonly id: RefineScenarioId; readonly label: string; readonly attempts: readonly { readonly sql: string; readonly critique: string }[] }[] = [
  {
    id: "first-try",
    label: "Passes on the first attempt",
    attempts: [{ sql: "SELECT id, name, department FROM employees WHERE department = 'Engineering';", critique: "APPROVE: matches the plan." }],
  },
  {
    id: "fixed-after-feedback",
    label: "Fails validation, then passes",
    attempts: [
      { sql: "SELECT * FROM employees WHERE department = 'Engineering';", critique: "REJECT: selects every column, including private ones." },
      { sql: "SELECT id, name, phone FROM employees WHERE department = 'Engineering';", critique: "REJECT: phone is not in the plan." },
      { sql: "SELECT id, name, department FROM employees WHERE department = 'Engineering';", critique: "APPROVE: matches the plan." },
    ],
  },
  {
    id: "exhausted",
    label: "Never passes",
    attempts: [
      { sql: "SELECT * FROM employees;", critique: "REJECT: no filter, and every column." },
      { sql: "SELECT id, name, salary FROM employees WHERE department = 'Engineering';", critique: "REJECT: salary is private." },
      { sql: "SELECT e.* FROM employees e WHERE e.department = 'Engineering';", critique: "REJECT: e.* still selects every column." },
      { sql: "DELETE FROM employees WHERE department = 'Engineering';", critique: "REJECT: this deletes rows." },
      { sql: "SELECT id, name, phone FROM employees WHERE department = 'Engineering';", critique: "REJECT: phone is private." },
    ],
  },
];

/** Hypothetical durations for the refinement loop's two model calls per attempt. */
export const REFINE_DURATIONS = { generate: 1500, critique: 1100 } as const;
