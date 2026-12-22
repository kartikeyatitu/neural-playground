/**
 * The Messages and Roles module's educational conversation, used by the Learn figures, the
 * Experiment's default state and the Implement examples.
 */
import type { MessageRole } from "../../lib/prompting/messages";

export interface SeedMessage {
  role: MessageRole;
  content: string;
}

export const SQL_CONVERSATION: readonly SeedMessage[] = [
  { role: "system", content: "You are a PostgreSQL expert. Generate only read-only SQL." },
  { role: "user", content: "Do not include employee salaries." },
  { role: "assistant", content: "Understood. I will exclude salary information." },
  { role: "user", content: "Schema: employees(id, name, department, salary). Task: Retrieve employees in Engineering." },
];

/** A follow-up turn used to show how each request resends the whole history. */
export const SQL_FOLLOW_UP: readonly SeedMessage[] = [
  { role: "assistant", content: "SELECT id, name, department FROM employees WHERE department = 'Engineering';" },
  { role: "user", content: "Now sort them by name." },
];

/** Labelled illustrative: written by hand for the lesson, not produced by a model. */
export const ILLUSTRATIVE_REPLY_NOTE = "The assistant turns are written by hand for this lesson. No model produced them.";
