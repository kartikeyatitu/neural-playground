import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { CODE_SNIPPETS } from "../../content/implement/tokenization/code-snippets.generated";
import { LESSONS } from "../../content/implement/tokenization/lessons";

function extractRegions(source: string): Record<string, string> {
  const regions: Record<string, string> = {};
  const pattern = /^\/\/ #region ([\w-]+)\n([\s\S]*?)^\/\/ #endregion$/gm;
  for (const match of source.matchAll(pattern)) regions[match[1] ?? ""] = (match[2] ?? "").replace(/\n$/, "");
  return regions;
}

describe("code shown on the Implement page", () => {
  it("matches the source files exactly (run `npm run snippets` if this fails)", () => {
    for (const [name, snippet] of Object.entries(CODE_SNIPPETS)) {
      const regions = extractRegions(readFileSync(snippet.file, "utf8"));
      expect(regions[name], name).toBe(snippet.code);
    }
  });

  it("covers every region in the course source", () => {
    for (const file of ["basics.ts", "bpe.ts", "subword.ts"]) {
      const regions = extractRegions(readFileSync(`lib/tokenizer-course/${file}`, "utf8"));
      for (const name of Object.keys(regions)) expect(Object.hasOwn(CODE_SNIPPETS, name), name).toBe(true);
    }
  });

  it("every snippet a lesson references exists", () => {
    for (const lesson of LESSONS) {
      for (const name of [...lesson.code, lesson.exercise.solution]) {
        expect(Object.hasOwn(CODE_SNIPPETS, name), `${lesson.id}: ${name}`).toBe(true);
      }
    }
  });
});

describe("lesson content", () => {
  it("has one lesson per runtime lesson ID, in order", async () => {
    const { LESSON_IDS } = await import("./runtime");
    expect(LESSONS.map((lesson) => lesson.id)).toEqual([...LESSON_IDS]);
  });

  it("gives every lesson the required parts", () => {
    for (const lesson of LESSONS) {
      expect(lesson.code.length, lesson.id).toBeGreaterThan(0);
      expect(lesson.functions.length, lesson.id).toBeGreaterThan(0);
      expect(lesson.edgeCases.length, lesson.id).toBeGreaterThan(0);
      expect(lesson.quiz.length, lesson.id).toBeGreaterThan(0);
      for (const question of lesson.quiz) {
        expect(question.options[question.answer], lesson.id).toBeDefined();
      }
    }
  });
});
