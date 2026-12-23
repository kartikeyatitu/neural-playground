/**
 * Deterministic validators and a bounded generate-and-verify loop. The "generator" here is a fixed
 * list of hand-written candidate outputs, supplied by the caller: no model generates or verifies
 * anything. The loop shows the control flow an application would use around a real model.
 */

// #region validation-types
export interface ValidationResult {
  valid: boolean;
  /** Each problem in words; empty when valid. Used to build the correction request. */
  errors: string[];
}

const ok = (): ValidationResult => ({ valid: true, errors: [] });
/** Valid exactly when there are no errors. */
const fromErrors = (errors: string[]): ValidationResult => ({ valid: errors.length === 0, errors });
// #endregion

// #region validate-sql
const WRITE_KEYWORDS = ["insert", "update", "delete", "merge", "drop", "alter", "create", "truncate", "grant", "revoke", "copy", "call", "do"] as const;

/** Removes string literals, quoted identifiers and comments, so keywords inside them are ignored. */
export function stripSqlLiterals(sql: string): string {
  return sql
    .replace(/--[^\n]*/g, " ")
    .replace(/\/\*[\s\S]*?\*\//g, " ")
    .replace(/'(?:[^']|'')*'/g, "''")
    .replace(/"(?:[^"]|"")*"/g, '""');
}

/**
 * A teaching validator for one read-only query, NOT a SQL parser: exactly one statement, starting
 * with SELECT or WITH, no write keyword anywhere outside literals and comments, and none of the
 * forbidden columns. A real application parses the SQL and, more importantly, runs it with a
 * read-only database role.
 */
export function validateReadOnlySql(sql: string, forbiddenColumns: readonly string[] = []): ValidationResult {
  const code = stripSqlLiterals(sql).trim();
  if (code === "") return fromErrors(["The output is empty; expected one SQL query."]);
  const errors: string[] = [];
  const statements = code.split(";").map((s) => s.trim()).filter((s) => s !== "");
  if (statements.length !== 1) errors.push(`Expected exactly one statement, found ${statements.length}.`);
  const words: readonly string[] = code.toLowerCase().match(/[a-z_][a-z0-9_]*/g) ?? [];
  if (words[0] !== "select" && words[0] !== "with") errors.push(`The query must start with SELECT or WITH, not ${words[0]?.toUpperCase() ?? "nothing"}.`);
  const writes = WRITE_KEYWORDS.filter((k) => words.includes(k));
  if (writes.length > 0) errors.push(`Write or DDL keyword found: ${writes.map((w) => w.toUpperCase()).join(", ")}.`);
  if (/select\s+(distinct\s+)?\*/i.test(code) || /\.\*/.test(code)) errors.push("SELECT * would include every column, including forbidden ones; list the columns.");
  const forbidden = forbiddenColumns.filter((c) => words.includes(c.toLowerCase()));
  if (forbidden.length > 0) errors.push(`Forbidden column referenced: ${forbidden.join(", ")}.`);
  return fromErrors(errors);
}
// #endregion

// #region validate-json
export type FieldType = "string" | "number" | "string|null" | "number|null";

/** Parses `text` as one JSON object and checks it has exactly the given fields with the given types. */
export function validateJsonFields(text: string, fields: Readonly<Record<string, FieldType>>): ValidationResult {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return fromErrors(["The output is not valid JSON."]);
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) return fromErrors(["The output must be one JSON object."]);
  const object = value as Record<string, unknown>;
  const errors: string[] = [];
  for (const [name, type] of Object.entries(fields)) {
    if (!Object.hasOwn(object, name)) {
      errors.push(`Missing field “${name}”.`);
      continue;
    }
    const field = object[name];
    const base = type.replace("|null", "");
    const typeOk = (field === null && type.endsWith("|null")) || typeof field === base;
    if (!typeOk) errors.push(`Field “${name}” must be ${type.replace("|", " or ")}, not ${field === null ? "null" : typeof field}.`);
  }
  for (const name of Object.keys(object)) if (!Object.hasOwn(fields, name)) errors.push(`Unexpected field “${name}”.`);
  return fromErrors(errors);
}
// #endregion

// #region validate-label
/** The output must be exactly one of the labels, ignoring surrounding whitespace only. */
export function validateLabel(text: string, labels: readonly string[]): ValidationResult {
  const value = text.trim();
  return labels.includes(value) ? ok() : fromErrors([`“${value}” is not one of: ${labels.join(", ")}.`]);
}
// #endregion

// #region generate-verify
export type AttemptStatus = "accepted" | "rejected";
export type LoopOutcome = "accepted" | "exhausted" | "no-candidates";

export interface Attempt {
  number: number;
  candidate: string;
  status: AttemptStatus;
  errors: readonly string[];
  /** The request the application would send next, built from the errors; absent after the last attempt. */
  correction?: string;
}

export interface LoopTrace {
  outcome: LoopOutcome;
  attempts: Attempt[];
}

/** The follow-up request built from a failed check: the errors, then what to return. */
export function buildCorrectionRequest(errors: readonly string[]): string {
  return ["The previous output failed validation:", ...errors.map((e) => `- ${e}`), "Return a corrected output only."].join("\n");
}

/**
 * Bounded generate-and-verify: try each candidate in order, stop at the first valid one, and never
 * make more than `maxAttempts` attempts. `candidates` stands in for successive model outputs.
 */
export function runGenerateVerify(candidates: readonly string[], validate: (candidate: string) => ValidationResult, maxAttempts: number): LoopTrace {
  if (!Number.isInteger(maxAttempts) || maxAttempts < 1) throw new RangeError("maxAttempts must be a whole number ≥ 1");
  if (candidates.length === 0) return { outcome: "no-candidates", attempts: [] };
  const attempts: Attempt[] = [];
  const limit = Math.min(maxAttempts, candidates.length);
  for (let i = 0; i < limit; i++) {
    const candidate = candidates[i] ?? "";
    const result = validate(candidate);
    if (result.valid) {
      attempts.push({ number: i + 1, candidate, status: "accepted", errors: [] });
      return { outcome: "accepted", attempts };
    }
    const last = i === limit - 1;
    attempts.push({ number: i + 1, candidate, status: "rejected", errors: result.errors, ...(last ? {} : { correction: buildCorrectionRequest(result.errors) }) });
  }
  return { outcome: "exhausted", attempts };
}
// #endregion
