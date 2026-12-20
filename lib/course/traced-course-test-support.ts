/**
 * Shared Vitest suites for the traced Implement courses (Modules 06–08): content structure, snippet
 * drift, and the "every quoted line is real code" check. Imported only by test files.
 */
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { TracedLessonContent } from "../../content/implement/types";
import type { CandidateExercise } from "./course-tests";

interface Snippet {
  file: string;
  code: string;
}

export interface TracedCourseSpec<Id extends string> {
  name: string;
  /** Course lesson ids from the registry (excluding the introduction). */
  courseIds: readonly Id[];
  /** The navigator's lesson ids, starting with the introduction. */
  navigatorIds: readonly string[];
  content: readonly TracedLessonContent<Id>[];
  snippets: Readonly<Record<string, Snippet>>;
  exercises: Readonly<Record<Id, CandidateExercise>>;
  /** Files whose `// #region` blocks must all appear in the snippets. */
  regionFiles: readonly string[];
  /** Valid link targets. */
  learnPath: string;
  learnSections: readonly string[];
  experimentPath: string;
  explorerIds: readonly string[];
  pipelineStageIds: readonly string[];
}

function extractRegions(source: string): Record<string, string> {
  const regions: Record<string, string> = {};
  for (const match of source.matchAll(/^\/\/ #region ([\w-]+)\n([\s\S]*?)^\/\/ #endregion$/gm)) regions[match[1] ?? ""] = (match[2] ?? "").replace(/\n$/, "");
  return regions;
}
function extractFunction(source: string, name: string): string | undefined {
  return source.match(new RegExp(`^(?:\\/\\*\\*[^\\n]*\\*\\/\\n)?(?:export )?function ${name}\\([\\s\\S]*?^}$`, "m"))?.[0];
}

export function describeTracedCourse<Id extends string>(spec: TracedCourseSpec<Id>): void {
  const lines = (name: string) => (spec.snippets[name]?.code ?? "").split("\n");

  describe(`${spec.name} course structure`, () => {
    it("has an introduction followed by the registry's lessons, in order, all with content", () => {
      expect(spec.navigatorIds.slice(1)).toEqual([...spec.courseIds]);
      expect(spec.content.map((lesson) => lesson.id)).toEqual([...spec.courseIds]);
    });

    it("shows the source exactly (run `npm run snippets` if this fails) and every region of the course files", () => {
      for (const [name, snippet] of Object.entries(spec.snippets)) {
        const source = readFileSync(snippet.file, "utf8");
        expect(extractRegions(source)[name] ?? extractFunction(source, name), name).toBe(snippet.code);
      }
      for (const file of spec.regionFiles) for (const name of Object.keys(extractRegions(readFileSync(file, "utf8")))) expect(Object.hasOwn(spec.snippets, name), `${file}: ${name}`).toBe(true);
    });

    it("has the source of every exercise candidate", () => {
      for (const id of spec.courseIds) for (const c of spec.exercises[id].candidates) expect(spec.snippets[c.snippet], `${id}: ${c.snippet}`).toBeDefined();
    });
  });

  describe.each(spec.content.map((lesson) => [lesson.id, lesson] as const))(`${spec.name} lesson %s`, (_, lesson) => {
    it("has every required part", () => {
      expect(lesson.objectives.length).toBeGreaterThanOrEqual(2);
      expect(lesson.concept.length).toBeGreaterThanOrEqual(2);
      expect(lesson.connection.length).toBeGreaterThan(40);
      expect(lesson.shapes.length).toBeGreaterThanOrEqual(1);
      expect(lesson.worked.length).toBeGreaterThanOrEqual(4);
      expect(lesson.trace.steps.length).toBeGreaterThanOrEqual(3);
      expect(lesson.walkthrough.length).toBeGreaterThanOrEqual(5);
      expect(lesson.concepts.length).toBeGreaterThanOrEqual(3);
      expect(lesson.mistakes.length).toBeGreaterThanOrEqual(3);
      expect(lesson.quiz).toHaveLength(4);
      for (const q of lesson.quiz) expect(q.answer).toBeLessThan(q.options.length);
      for (const part of [lesson.complexity.time, lesson.complexity.auxiliary, lesson.complexity.total]) expect(part.length).toBeGreaterThan(3);
      for (const stage of lesson.diagram.highlight) expect(spec.pipelineStageIds).toContain(stage);
    });

    it("quotes only real code: every walkthrough and trace line appears verbatim in its snippet", () => {
      for (const item of [...lesson.code, ...lesson.sharedCode]) expect(spec.snippets[item.snippet], item.snippet).toBeDefined();
      for (const item of lesson.walkthrough) expect(lines(item.snippet).some((l) => l.includes(item.line)), `${item.snippet}: ${item.line}`).toBe(true);
      for (const step of lesson.trace.steps) expect(lines(lesson.trace.snippet).some((l) => l.includes(step.line)), `${lesson.trace.snippet}: ${step.line}`).toBe(true);
    });

    it("traces real, finite data with valid highlights", () => {
      for (const step of lesson.trace.steps) {
        for (const t of step.tensors) {
          const rows = t.tensor.values.length;
          const columns = t.tensor.values[0]?.length ?? 0;
          expect(t.tensor.rowLabels).toHaveLength(rows);
          expect(t.tensor.columnLabels).toHaveLength(columns);
          if (t.highlightRow !== undefined) expect(t.highlightRow).toBeLessThan(rows);
          if (t.highlightColumn !== undefined) expect(t.highlightColumn).toBeLessThan(columns);
          expect(t.tensor.values.flat().every((v) => Number.isFinite(v) || v === -Infinity)).toBe(true);
        }
      }
      for (const row of lesson.worked) expect(row.result).not.toMatch(/NaN|^undefined|[[,(] ?undefined/);
    });

    it("links only to Learn sections and explorers that exist", () => {
      for (const link of lesson.related) {
        const [path, hash = ""] = link.href.split("#");
        if (path === spec.learnPath) expect(spec.learnSections, link.href).toContain(hash);
        else if (path === spec.experimentPath) expect(spec.explorerIds, link.href).toContain(hash);
        else throw new Error(`Unexpected link ${link.href}`);
      }
    });
  });
}
