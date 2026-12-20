import { describe, expect, it } from "vitest";
import { MULTI_HEAD_COURSE_LESSON_IDS, MULTI_HEAD_EXERCISES } from "../../../lib/multi-head-course/registry";
import { multiHeadAttentionLesson } from "../../lessons/multi-head-attention";
import { CODE_SNIPPETS } from "./code-snippets.generated";
import { MULTI_HEAD_LESSON_CONTENT } from "./course-lessons";
import { MULTI_HEAD_INTRODUCTION, MULTI_HEAD_LESSON_IDS, MULTI_HEAD_LESSONS } from "./lessons";

const snippetLines = (name: string) => (CODE_SNIPPETS[name]?.code ?? "").split("\n");
const LEARN_SECTIONS = multiHeadAttentionLesson.sections.map((section) => section.id);

describe("Multi-Head Attention course structure", () => {
  it("has an introduction and twelve lessons in five chapters, matching the registry", () => {
    expect(MULTI_HEAD_LESSONS.map((lesson) => lesson.id)).toEqual([...MULTI_HEAD_LESSON_IDS]);
    expect(MULTI_HEAD_LESSON_IDS.slice(1)).toEqual([...MULTI_HEAD_COURSE_LESSON_IDS]);
    expect(MULTI_HEAD_LESSON_CONTENT.map((lesson) => lesson.id)).toEqual([...MULTI_HEAD_COURSE_LESSON_IDS]);
    const chapters = MULTI_HEAD_LESSONS.flatMap((lesson) => (lesson.chapter ? [lesson.chapter] : []));
    expect(chapters.filter((c, i) => chapters.indexOf(c) === i)).toHaveLength(5);
    expect(MULTI_HEAD_LESSONS[0]?.chapter).toBeUndefined();
  });

  it("explains the programming concepts and the complexity conventions in the introduction", () => {
    const names = MULTI_HEAD_INTRODUCTION.concepts.map((concept) => concept.name).join(" ");
    for (const required of ["slice", "map", "reduce", "Pure functions", "Interfaces", "Optional", "Discriminated unions", "Generics"]) expect(names).toContain(required);
    expect(MULTI_HEAD_INTRODUCTION.complexity.join(" ")).toMatch(/Auxiliary space .* Total space/);
  });
});

describe.each(MULTI_HEAD_LESSON_CONTENT.map((lesson) => [lesson.id, lesson] as const))("lesson %s", (id, lesson) => {
  it("has every required part", () => {
    expect(lesson.objectives.length).toBeGreaterThanOrEqual(3);
    expect(lesson.concept.length).toBeGreaterThanOrEqual(2);
    expect(lesson.connection.length).toBeGreaterThan(40);
    expect(lesson.formula.expression.length).toBeGreaterThan(5);
    expect(lesson.shapes.length).toBeGreaterThanOrEqual(2);
    expect(lesson.diagram.highlight.length).toBeGreaterThanOrEqual(1);
    expect(lesson.worked.length).toBeGreaterThanOrEqual(4);
    expect(lesson.trace.steps.length).toBeGreaterThanOrEqual(3);
    expect(lesson.code.length).toBeGreaterThanOrEqual(1);
    expect(lesson.walkthrough.length).toBeGreaterThanOrEqual(5);
    expect(lesson.concepts.length).toBeGreaterThanOrEqual(3);
    expect(lesson.mistakes.length).toBeGreaterThanOrEqual(3);
    expect(lesson.related.length).toBeGreaterThanOrEqual(2);
    expect(lesson.quiz).toHaveLength(4);
    expect(MULTI_HEAD_EXERCISES[id].candidates).toHaveLength(3);
  });

  it("states time, auxiliary space and total space", () => {
    for (const part of [lesson.complexity.time, lesson.complexity.auxiliary, lesson.complexity.total, lesson.complexity.note]) expect(part.length).toBeGreaterThan(3);
    expect(lesson.complexity.time).toMatch(/O\(/);
  });

  it("shows real snippets, and every walkthrough and trace line appears verbatim in its snippet", () => {
    for (const item of [...lesson.code, ...lesson.sharedCode]) expect(CODE_SNIPPETS[item.snippet], item.snippet).toBeDefined();
    for (const item of lesson.walkthrough) expect(snippetLines(item.snippet).some((line) => line.includes(item.line)), `${item.snippet}: ${item.line}`).toBe(true);
    for (const step of lesson.trace.steps) expect(snippetLines(lesson.trace.snippet).some((line) => line.includes(step.line)), `${lesson.trace.snippet}: ${step.line}`).toBe(true);
  });

  it("traces real data with highlights inside the matrices", () => {
    for (const step of lesson.trace.steps) {
      for (const t of step.tensors) {
        const rows = t.tensor.values.length;
        const columns = t.tensor.values[0]?.length ?? 0;
        expect(t.tensor.rowLabels).toHaveLength(rows);
        expect(t.tensor.columnLabels).toHaveLength(columns);
        if (t.highlightRow !== undefined) expect(t.highlightRow).toBeLessThan(rows);
        if (t.highlightColumn !== undefined) expect(t.highlightColumn).toBeLessThan(columns);
        if (t.groupWidth !== undefined) expect(columns % t.groupWidth).toBe(0);
        // Finite numbers, or −∞ exactly where a mask blocks a score.
        expect(t.tensor.values.flat().every((v) => Number.isFinite(v) || v === -Infinity)).toBe(true);
      }
    }
  });

  it("has valid quiz answers and worked results", () => {
    for (const q of lesson.quiz) expect(q.answer).toBeLessThan(q.options.length);
    // No NaN and no missing value printed as “undefined” (an error message may use the word).
    for (const row of lesson.worked) expect(row.result).not.toMatch(/NaN|^undefined|[[,(] ?undefined/);
  });

  it("links to existing Learn sections and Experiment explorers", () => {
    for (const link of lesson.related) {
      expect(link.href).toMatch(/^\/learn\/multi-head-attention(\/experiment)?(#[\w-]+)?$/);
      const [path, hash] = link.href.split("#");
      if (hash && path === "/learn/multi-head-attention") expect(LEARN_SECTIONS, link.href).toContain(hash);
      if (hash && path?.endsWith("/experiment")) expect(["shapes", "projections", "head", "compare", "output", "pipeline"]).toContain(hash);
    }
  });
});

describe("course quiz answers", () => {
  it("are not always in the same position", () => {
    const positions = MULTI_HEAD_LESSON_CONTENT.flatMap((lesson) => lesson.quiz.map((q) => q.answer));
    expect(positions.filter((p, i) => positions.indexOf(p) === i).length).toBeGreaterThan(2);
  });
});
