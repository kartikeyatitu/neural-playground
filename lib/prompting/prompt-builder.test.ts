import { describe, expect, it } from "vitest";
import { SQL_PROMPT } from "../../content/prompt-engineering/prompt-presets";
import {
  MAX_PROMPT_CHARACTERS,
  MAX_SECTION_CHARACTERS,
  PROMPT_SECTION_IDS,
  ablatePrompt,
  buildPrompt,
  normalizeContent,
  partitionSections,
  promptSections,
  textStats,
  validatePrompt,
} from "./prompt-builder";

const SQL_TEXT = [
  "ROLE\nYou are a PostgreSQL expert.",
  "TASK\nRetrieve employees in Engineering.",
  "CONTEXT\nTable: employees(id, name, department, salary).",
  "CONSTRAINTS\nGenerate only read-only SQL. Do not retrieve salary information.",
  "OUTPUT FORMAT\nReturn only SQL.",
].join("\n\n");

// #region tests-build-prompt
describe("buildPrompt", () => {
  it("assembles the Learn lesson's SQL prompt exactly, skipping the empty examples section", () => {
    expect(buildPrompt(SQL_PROMPT)).toBe(SQL_TEXT);
  });

  it("always uses the fixed section order, whatever order the object's keys were written in", () => {
    const shuffled = { outputFormat: "F", task: "T", role: "R" };
    expect(buildPrompt(shuffled)).toBe("ROLE\nR\n\nTASK\nT\n\nOUTPUT FORMAT\nF");
    expect(promptSections(SQL_PROMPT).map((s) => s.id)).toEqual(PROMPT_SECTION_IDS.filter((id) => id !== "examples"));
  });

  it("drops empty, whitespace-only and missing sections", () => {
    expect(buildPrompt({ task: "T", role: "   ", context: "\n\t\n", constraints: "" })).toBe("TASK\nT");
    expect(buildPrompt({})).toBe("");
  });

  it("keeps line breaks inside a section but trims its ends and normalises Windows line endings", () => {
    expect(buildPrompt({ context: "\n\n  line 1\r\n\r\nline 3  \n" })).toBe("CONTEXT\nline 1\n\nline 3");
    expect(normalizeContent(undefined)).toBe("");
  });

  it("leaves out excluded sections (ablation) and is pure: the input is not changed", () => {
    const before = JSON.stringify(SQL_PROMPT);
    expect(buildPrompt(SQL_PROMPT, ["constraints", "role"])).toBe([SQL_TEXT.split("\n\n")[1], SQL_TEXT.split("\n\n")[2], SQL_TEXT.split("\n\n")[4]].join("\n\n"));
    expect(JSON.stringify(SQL_PROMPT)).toBe(before);
    expect(buildPrompt(SQL_PROMPT, ["constraints"])).toBe(buildPrompt(SQL_PROMPT, ["constraints"]));
  });
});
// #endregion


describe("textStats", () => {
  it("counts code points, not UTF-16 units", () => {
    expect(textStats("café 🙂")).toEqual({ characters: 6, lines: 1 });
    expect("café 🙂".length).toBe(7);
  });

  it("counts lines, with 0 for empty text", () => {
    expect(textStats("")).toEqual({ characters: 0, lines: 0 });
    expect(textStats("a\nb\n")).toEqual({ characters: 4, lines: 3 });
    expect(textStats(SQL_TEXT).lines).toBe(14);
  });
});

describe("validatePrompt", () => {
  it("accepts the SQL prompt", () => {
    expect(validatePrompt(SQL_PROMPT)).toEqual([]);
  });

  it("reports a missing task as an error, also when the task is only excluded or blank", () => {
    expect(validatePrompt({ role: "R" }).map((i) => i.code)).toEqual(["missing-task"]);
    expect(validatePrompt(SQL_PROMPT, ["task"]).map((i) => i.code)).toEqual(["missing-task"]);
    expect(validatePrompt({ ...SQL_PROMPT, task: "  " })[0]?.severity).toBe("error");
  });

  it("warns, without failing, when there is no output format", () => {
    const issues = validatePrompt(SQL_PROMPT, ["outputFormat"]);
    expect(issues).toEqual([expect.objectContaining({ code: "no-output-format", severity: "warning" })]);
  });

  it("enforces the playground's length limits, errors before warnings", () => {
    const long = "x".repeat(MAX_SECTION_CHARACTERS + 1);
    expect(validatePrompt({ task: long }).map((i) => i.code)).toEqual(["section-too-long", "no-output-format"]);
    const nearLimit = "y".repeat(MAX_SECTION_CHARACTERS);
    const codes = validatePrompt({ task: nearLimit, context: nearLimit, constraints: nearLimit, outputFormat: "F" }).map((i) => i.code);
    expect(codes).toEqual(["prompt-too-long"]);
    expect(MAX_PROMPT_CHARACTERS).toBeLessThan(3 * MAX_SECTION_CHARACTERS + 100);
  });
});

describe("ablatePrompt", () => {
  it("compares the complete prompt with the prompt minus the excluded sections", () => {
    const result = ablatePrompt(SQL_PROMPT, ["constraints"]);
    expect(result.complete).toBe(SQL_TEXT);
    expect(result.modified).not.toContain("CONSTRAINTS");
    expect(result.removed.map((s) => s.id)).toEqual(["constraints"]);
    expect(result.kept.map((s) => s.id)).toEqual(["role", "task", "context", "outputFormat"]);
  });

  it("does not count an empty section as removed", () => {
    const result = ablatePrompt(SQL_PROMPT, ["examples"]);
    expect(result.removed).toEqual([]);
    expect(result.modified).toBe(result.complete);
  });

  it("partitions into kept and removed with nothing lost or duplicated", () => {
    const [kept, removed] = partitionSections(SQL_PROMPT, ["role", "outputFormat"]);
    expect([...kept, ...removed].map((s) => s.id).sort()).toEqual(promptSections(SQL_PROMPT).map((s) => s.id).sort());
  });
});

describe("edge cases (stabilization review)", () => {
  it("counts Unicode code points, not grapheme clusters: composed characters count as several", () => {
    expect(textStats("👨‍👩‍👧").characters).toBe(5); // three people joined by two zero-width joiners: one visible emoji
    expect(textStats("é").characters).toBe(2); // e + combining acute accent: one visible é
    expect(textStats("é").characters).toBe(1); // the precomposed é
  });

  it("an all-empty or all-excluded configuration builds an empty prompt and reports the missing task", () => {
    expect(buildPrompt({ role: " ", task: "\n" })).toBe("");
    expect(buildPrompt(SQL_PROMPT, [...PROMPT_SECTION_IDS])).toBe("");
    expect(validatePrompt(SQL_PROMPT, [...PROMPT_SECTION_IDS]).map((i) => i.code)).toEqual(["missing-task"]);
  });

  it("excluding an id twice is the same as excluding it once", () => {
    expect(buildPrompt(SQL_PROMPT, ["role", "role"])).toBe(buildPrompt(SQL_PROMPT, ["role"]));
  });
});
