import { describe, expect, it } from "vitest";
import { buildPrompt, textStats } from "../../lib/prompting/prompt-builder";
import { SQL_CONVERSATION } from "./conversation";
import type { PromptingFigure } from "./figure-types";
import { FIG_ABLATION_CONSTRAINTS, FIG_ANATOMY, FIG_CONVERSATION, FIG_PRIORITY_TRUST, FIG_REQUEST_GROWTH, FIG_STRING_VS_MESSAGES } from "./lesson-figures";
import { PROMPT_PRESETS, SQL_PROMPT } from "./prompt-presets";

function as<K extends PromptingFigure["kind"]>(figure: PromptingFigure, kind: K): Extract<PromptingFigure, { kind: K }> {
  if (figure.kind !== kind) throw new Error(`expected ${kind}, got ${figure.kind}`);
  return figure as Extract<PromptingFigure, { kind: K }>;
}

describe("Prompt Engineering lesson figures", () => {
  it("uses the specified PostgreSQL example word for word", () => {
    expect(SQL_PROMPT).toEqual({
      role: "You are a PostgreSQL expert.",
      task: "Retrieve employees in Engineering.",
      context: "Table: employees(id, name, department, salary).",
      constraints: "Generate only read-only SQL. Do not retrieve salary information.",
      examples: "",
      outputFormat: "Return only SQL.",
    });
  });

  it("anatomy: shows the five non-empty sections and the exact assembled text", () => {
    const figure = as(FIG_ANATOMY, "anatomy");
    expect(figure.sections.map((s) => s.heading)).toEqual(["ROLE", "TASK", "CONTEXT", "CONSTRAINTS", "OUTPUT FORMAT"]);
    expect(figure.assembled).toBe(buildPrompt(SQL_PROMPT));
    expect(figure.characters).toBe(textStats(figure.assembled).characters);
    for (const s of figure.sections) expect(s.contribution.length, s.id).toBeGreaterThan(20);
  });

  it("ablation: removes a section that exists and explains what it leaves open", () => {
    const figure = as(FIG_ABLATION_CONSTRAINTS, "ablation");
    expect(figure.complete.map((s) => s.id)).toContain(figure.removed);
    expect(figure.leftOpen).toContain("SELECT *");
  });

  it("conversation: uses the specified conversation, and without history sends only the system and the last user message", () => {
    expect(SQL_CONVERSATION.map((m) => `${m.role}: ${m.content}`)).toEqual([
      "system: You are a PostgreSQL expert. Generate only read-only SQL.",
      "user: Do not include employee salaries.",
      "assistant: Understood. I will exclude salary information.",
      "user: Schema: employees(id, name, department, salary). Task: Retrieve employees in Engineering.",
    ]);
    expect(as(FIG_CONVERSATION, "conversation").sentWithoutHistory).toEqual([true, false, false, true]);
    expect(as(FIG_STRING_VS_MESSAGES, "stringVsMessages").single.split("\n")).toHaveLength(4);
  });

  it("request growth: every request repeats the earlier ones, so characters strictly increase and each ends with a user turn", () => {
    const { requests } = as(FIG_REQUEST_GROWTH, "requestGrowth");
    for (let i = 1; i < requests.length; i++) {
      expect(requests[i]?.characters ?? 0).toBeGreaterThan(requests[i - 1]?.characters ?? 0);
      expect(requests[i]?.roles.slice(0, requests[i - 1]?.roles.length)).toEqual(requests[i - 1]?.roles);
    }
    for (const r of requests) expect(r.roles.at(-1)).toBe("user");
  });

  it("priority and trust: tool results and assistant messages carry no instruction authority", () => {
    const { items } = as(FIG_PRIORITY_TRUST, "priorityTrust");
    expect(items.filter((i) => i.priority === "none").map((i) => i.role)).toEqual(["assistant", "tool"]);
  });

  it("every preset has a task and an ablation note for each non-empty component", () => {
    for (const preset of PROMPT_PRESETS) {
      expect(preset.config.task.trim(), preset.id).not.toBe("");
      for (const [id, text] of Object.entries(preset.config)) if (text.trim() !== "") expect(preset.ablationNotes[id as keyof typeof preset.ablationNotes], `${preset.id}.${id}`).toBeDefined();
    }
  });
});
