/**
 * Example prompts for the Prompt Fundamentals module. The SQL example is the one the Learn lesson
 * uses throughout. Ablation notes explain what removing a component leaves open *for this example*;
 * they describe the prompt, never a model's response.
 */
import type { PromptConfig, PromptSectionId } from "../../lib/prompting/prompt-builder";

export const PROMPT_PRESET_IDS = ["sql", "resume", "support"] as const;
export type PromptPresetId = (typeof PROMPT_PRESET_IDS)[number];

export interface PromptPreset {
  id: PromptPresetId;
  label: string;
  description: string;
  config: Required<PromptConfig>;
  ablationNotes: Readonly<Partial<Record<PromptSectionId, string>>>;
}

/** The Learn lesson's running example, exactly as specified. */
export const SQL_PROMPT: Required<PromptConfig> = {
  role: "You are a PostgreSQL expert.",
  task: "Retrieve employees in Engineering.",
  context: "Table: employees(id, name, department, salary).",
  constraints: "Generate only read-only SQL. Do not retrieve salary information.",
  examples: "",
  outputFormat: "Return only SQL.",
};

export const PROMPT_PRESETS: readonly PromptPreset[] = [
  {
    id: "sql",
    label: "SQL generation",
    description: "Turn a request into one PostgreSQL query. The Learn lesson's running example.",
    config: SQL_PROMPT,
    ablationNotes: {
      role: "Without the PostgreSQL role, nothing fixes the SQL dialect: MySQL or SQL Server syntax, such as `TOP 10` instead of `LIMIT 10`, satisfies the prompt just as well.",
      task: "Without the task, the prompt describes a table and some rules but asks for nothing.",
      context: "Without the schema, the model has to guess table and column names; `staff`, `dept` or `team` are as plausible as `employees.department`.",
      constraints: "Without the constraints, `SELECT *`, which returns salaries, and even statements that change data all satisfy the remaining instructions.",
      outputFormat: "Without the output format, an explanation, a Markdown code fence or several alternative queries are all acceptable, so a program cannot run the reply directly.",
    },
  },
  {
    id: "resume",
    label: "Resume extraction",
    description: "Pull structured fields out of free-text resume content.",
    config: {
      role: "You are a careful recruiting assistant who extracts information without guessing.",
      task: "Extract the candidate's name, email address, most recent job title and years of professional experience from the resume below.",
      context: "Resume:\nPriya Raman · priya.raman@example.com\nSenior Data Engineer, Northwind Analytics (2021–present)\nData Engineer, Contoso Retail (2017–2021)\nBSc Computer Science, 2017",
      constraints: "Use only information in the resume. If a field is missing or unclear, use null. Do not infer gender, age or nationality.",
      examples: "",
      outputFormat: "Return one JSON object with the keys name, email, currentTitle and yearsExperience, and nothing else.",
    },
    ablationNotes: {
      role: "Without the role, nothing asks for caution; the instruction not to guess still comes from the constraints.",
      task: "Without the task, the model is given a resume and rules but not told which fields to extract.",
      context: "Without the resume, there is nothing to extract from: any values returned would be invented.",
      constraints: "Without the constraints, estimating missing fields, or adding details such as age, is no longer ruled out, and a missing field has no agreed value.",
      outputFormat: "Without the output format, key names, nesting and even whether the reply is JSON at all are left open.",
    },
  },
  {
    id: "support",
    label: "Ticket classification",
    description: "Assign a support ticket to exactly one category.",
    config: {
      role: "You are a support triage specialist for a software company.",
      task: "Classify the support ticket below into exactly one category.",
      context: "Categories: billing, bug, feature-request, account-access, other.\nTicket: \"I was charged twice this month and now I can't log in to download the invoice.\"",
      constraints: "Choose the category that must be resolved first. Use other only if no category fits.",
      examples: "Ticket: \"The export button does nothing in Safari.\"\nCategory: bug",
      outputFormat: "Return only the category name, in lowercase.",
    },
    ablationNotes: {
      role: "Without the role, the classification has no stated perspective; the categories and constraints still carry most of the meaning.",
      task: "Without the task, nothing says the ticket should be classified rather than answered or summarised.",
      context: "Without the context, there is neither a ticket nor an agreed list of categories, so any label would be invented.",
      constraints: "Without the constraints, this ticket fits both billing and account-access, and nothing says how to choose between them.",
      examples: "Without the example, the prompt becomes zero-shot: the expected reply format must come from the output format alone.",
      outputFormat: "Without the output format, “Billing”, “billing issue” or a sentence of reasoning are all acceptable, so string comparison in code breaks.",
    },
  },
];

export function getPromptPreset(id: PromptPresetId): PromptPreset {
  const preset = PROMPT_PRESETS.find((p) => p.id === id);
  if (!preset) throw new Error(`Unknown prompt preset: ${id}`);
  return preset;
}
