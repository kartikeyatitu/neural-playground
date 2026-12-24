import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { CODE_SNIPPETS as MR_SNIPPETS } from "../../content/implement/messages-and-roles/code-snippets.generated";
import { MR_LESSONS } from "../../content/implement/messages-and-roles/lessons";
import { CODE_SNIPPETS as PF_SNIPPETS } from "../../content/implement/prompt-fundamentals/code-snippets.generated";
import { CODE_SNIPPETS as PT_SNIPPETS } from "../../content/implement/prompting-techniques/code-snippets.generated";
import { PT_LESSONS } from "../../content/implement/prompting-techniques/lessons";
import { TECHNIQUE_COURSE_LESSON_IDS, TECHNIQUE_COURSE_TESTS, TECHNIQUE_RUNNERS } from "./techniques-registry";
import { PF_LESSONS } from "../../content/implement/prompt-fundamentals/lessons";
import type { GuidedLessonContent } from "../../content/implement/types";
import { getLesson } from "../../content/lessons";
import { isHrefAvailable } from "../../content/module-registry";
import { runCourseTest, type CourseTest } from "../course/course-tests";
import { MESSAGE_COURSE_LESSON_IDS, MESSAGE_COURSE_TESTS, PROMPT_COURSE_LESSON_IDS, PROMPT_COURSE_TESTS } from "./registry";

// The same rules as scripts/generate-code-snippets.mjs, restated so the copies are checked independently.
function extractRegions(source: string): Record<string, string> {
  const regions: Record<string, string> = {};
  for (const match of source.matchAll(/^\/\/ #region ([\w-]+)\n([\s\S]*?)^\/\/ #endregion$/gm)) regions[match[1] ?? ""] = (match[2] ?? "").replace(/\n$/, "");
  return regions;
}
function extractFunction(source: string, name: string): string | undefined {
  return source.match(new RegExp(`^(?:\\/\\*\\*[^\\n]*\\*\\/\\n)?(?:export )?function ${name}\\([\\s\\S]*?^}$`, "m"))?.[0];
}

const COURSES: {
  name: string;
  ids: readonly string[];
  lessons: readonly GuidedLessonContent<string>[];
  snippets: Readonly<Record<string, { file: string; code: string }>>;
  tests: Readonly<Record<string, readonly CourseTest[]>>;
  module: "prompt-fundamentals" | "messages-and-roles" | "prompting-techniques";
  explorers: readonly string[];
}[] = [
  { name: "Prompt Fundamentals", ids: PROMPT_COURSE_LESSON_IDS, lessons: PF_LESSONS, snippets: PF_SNIPPETS, tests: PROMPT_COURSE_TESTS, module: "prompt-fundamentals", explorers: ["builder", "ablation"] },
  { name: "Messages and Roles", ids: MESSAGE_COURSE_LESSON_IDS, lessons: MR_LESSONS, snippets: MR_SNIPPETS, tests: MESSAGE_COURSE_TESTS, module: "messages-and-roles", explorers: ["builder", "compare"] },
  { name: "Prompting Techniques", ids: TECHNIQUE_COURSE_LESSON_IDS, lessons: PT_LESSONS, snippets: PT_SNIPPETS, tests: TECHNIQUE_COURSE_TESTS, module: "prompting-techniques", explorers: ["shots", "roles", "contrastive", "delimiters", "decomposition", "verify", "reasoning.prompts", "reasoning.calculation", "reasoning.votes", "reasoning.arithmetic", "chaining.workflow", "chaining.latency", "chaining.routing", "chaining.refinement"] },
];

describe.each(COURSES)("$name Implement course", ({ ids, lessons, snippets, tests, module, explorers }) => {
  it("has one lesson per registry ID, in order", () => {
    expect(lessons.map((l) => l.id)).toEqual([...ids]);
  });

  it("shows code that matches the source files exactly (run `npm run snippets` if this fails)", () => {
    for (const [name, snippet] of Object.entries(snippets)) {
      const source = readFileSync(snippet.file, "utf8");
      expect(extractRegions(source)[name] ?? extractFunction(source, name), name).toBe(snippet.code);
    }
  });

  it("references only existing snippets, and every walkthrough line appears verbatim in its snippet", () => {
    for (const lesson of lessons as readonly GuidedLessonContent<string>[]) {
      for (const { snippet } of lesson.code) expect(Object.hasOwn(snippets, snippet), `${lesson.id}: ${snippet}`).toBe(true);
      for (const { snippet, line } of lesson.walkthrough) {
        expect(lesson.code.some((c) => c.snippet === snippet), `${lesson.id}: walkthrough snippet ${snippet} is shown`).toBe(true);
        expect(snippets[snippet]?.code.split("\n"), `${lesson.id}: ${line}`).toContain(line);
      }
    }
  });

  it("passes every reference test against the real functions", () => {
    for (const id of ids) {
      const cases = tests[id] ?? [];
      expect(cases.length, id).toBeGreaterThan(0);
      for (const test of cases) expect(runCourseTest(test), `${id}: ${test.call}`).toMatchObject({ pass: true });
    }
  });

  it("has complete lessons: objectives, data flow, worked rows, exercises, mistakes and well-formed quizzes", () => {
    for (const lesson of lessons as readonly GuidedLessonContent<string>[]) {
      expect(lesson.objectives.length, lesson.id).toBeGreaterThan(0);
      expect(lesson.dataFlow.length, lesson.id).toBeGreaterThan(1);
      expect(lesson.worked.rows.length, lesson.id).toBeGreaterThan(0);
      for (const row of lesson.worked.rows) expect(row.result.trim(), `${lesson.id}: ${row.label}`).not.toBe("");
      expect(lesson.exercises.length, lesson.id).toBeGreaterThan(0);
      expect(lesson.alternatives.length, lesson.id).toBeGreaterThan(0);
      expect(lesson.quiz.length, lesson.id).toBeGreaterThan(1);
      for (const q of lesson.quiz) {
        expect(q.options[q.answer], q.question).toBeDefined();
        expect([...q.options].filter((o, i) => q.options.indexOf(o) !== i), q.question).toEqual([]);
      }
    }
  });

  it("links only to pages and sections that exist", () => {
    const learnSections = getLesson(module)?.sections.map((s) => s.id) ?? [];
    for (const lesson of lessons as readonly GuidedLessonContent<string>[]) {
      for (const { href } of lesson.related) {
        expect(isHrefAvailable(href), href).toBe(true);
        const [path, hash] = href.split("#");
        if (path === `/learn/${module}` && hash) expect(learnSections, href).toContain(hash);
        if (path === `/learn/${module}/experiment` && hash) expect(explorers, href).toContain(hash);
      }
    }
  });
});

describe("Prompting Techniques runners", () => {
  it("run on their default inputs and samples without failing", () => {
    for (const [id, runner] of Object.entries(TECHNIQUE_RUNNERS)) {
      expect(runner.run(runner.inputs.map((input) => input.defaultValue)), id).toMatchObject({ ok: true });
      for (const sample of runner.samples) expect(runner.run(sample.values), `${id}: ${sample.label}`).toMatchObject({ ok: true });
    }
  });

  it("report invalid learner input as a message instead of throwing", () => {
    expect(TECHNIQUE_RUNNERS["bounded-retry"]?.run(["a | b", "0"])).toMatchObject({ ok: false });
  });
});
