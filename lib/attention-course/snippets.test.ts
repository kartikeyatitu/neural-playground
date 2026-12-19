import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { CODE_SNIPPETS } from "../../content/implement/self-attention/code-snippets.generated";
import { COURSE_LESSON_CONTENT } from "../../content/implement/self-attention/course-lessons";
import { COURSE_LESSONS, SELF_ATTENTION_LESSON_IDS } from "../../content/implement/self-attention/lessons";
import { EXAMPLE_WEIGHTS, EXAMPLE_X } from "../../content/self-attention/example-data";
import { selfAttention } from "../attention/self-attention";
import { COURSE_LESSON_IDS, EXERCISES } from "./registry";
import { matrix } from "./runtime";

// The same rules as scripts/generate-code-snippets.mjs, restated so this test checks the copy independently.
function extractRegions(source: string): Record<string, string> {
  const regions: Record<string, string> = {};
  const pattern = /^\/\/ #region ([\w-]+)\n([\s\S]*?)^\/\/ #endregion$/gm;
  for (const match of source.matchAll(pattern)) regions[match[1] ?? ""] = (match[2] ?? "").replace(/\n$/, "");
  return regions;
}

function extractFunction(source: string, name: string): string | undefined {
  const pattern = new RegExp(`^(?:\\/\\*\\*[^\\n]*\\*\\/\\n)?(?:export )?function ${name}\\([\\s\\S]*?^}$`, "m");
  return source.match(pattern)?.[0];
}

const REGION_FILES = [
  "lib/attention/types.ts",
  "lib/attention/errors.ts",
  "lib/attention/matrix.ts",
  "lib/attention/projection.ts",
  "lib/attention/scores.ts",
  "lib/attention/softmax.ts",
  "lib/attention/masks.ts",
  "lib/attention/aggregation.ts",
  "lib/attention/scaled-dot-product.ts",
  "lib/attention/self-attention.ts",
  "lib/attention/complexity.ts",
  "lib/attention-course/candidates.ts",
];

describe("code shown on the Self-Attention Implement page", () => {
  it("matches the source files exactly (run `npm run snippets` if this fails)", () => {
    for (const [name, snippet] of Object.entries(CODE_SNIPPETS)) {
      const source = readFileSync(snippet.file, "utf8");
      const fromSource = extractRegions(source)[name] ?? extractFunction(source, name);
      expect(fromSource, name).toBe(snippet.code);
    }
  });

  it("includes every region of the course source", () => {
    for (const file of REGION_FILES) {
      for (const name of Object.keys(extractRegions(readFileSync(file, "utf8")))) {
        expect(Object.hasOwn(CODE_SNIPPETS, name), `${file}: ${name}`).toBe(true);
      }
    }
  });

  it("shows the library functions themselves, not course copies of them", () => {
    for (const name of ["transpose-matrix", "matrix-multiply", "softmax-working", "scaled-dot-product-attention", "self-attention"]) {
      expect(CODE_SNIPPETS[name]?.file, name).toMatch(/^lib\/attention\//);
    }
  });

  it("has a snippet for every exercise candidate", () => {
    for (const exercise of Object.values(EXERCISES)) {
      for (const candidate of exercise.candidates) expect(Object.hasOwn(CODE_SNIPPETS, candidate.snippet), candidate.snippet).toBe(true);
    }
  });
});

describe("lesson list and chapters", () => {
  it("lists the introduction and the fifteen lessons in course order", () => {
    expect(SELF_ATTENTION_LESSON_IDS.slice(1)).toEqual([...COURSE_LESSON_IDS]);
    expect(COURSE_LESSONS.map((lesson) => lesson.id)).toEqual([...SELF_ATTENTION_LESSON_IDS]);
  });

  it("groups the lessons into five chapters of consecutive lessons", () => {
    const chapters = COURSE_LESSONS.slice(1).map((lesson) => lesson.chapter);
    const order = chapters.filter((chapter, i) => chapters.indexOf(chapter) === i);
    expect(order).toEqual(["1 · Mathematical foundations", "2 · Constructing Q, K and V", "3 · Softmax and masking", "4 · Aggregation and complete attention", "5 · Positions and engineering quality"]);
    // Consecutive: once a chapter ends it never reappears.
    chapters.forEach((chapter, i) => {
      if (i > 0 && chapter !== chapters[i - 1]) expect(chapters.slice(0, i - 1)).not.toContain(chapter);
    });
    expect(COURSE_LESSONS[0]?.chapter).toBeUndefined();
  });
});

describe("lesson content", () => {
  it("covers every course lesson, in course order", () => {
    expect(COURSE_LESSON_CONTENT.map((lesson) => lesson.id)).toEqual([...COURSE_LESSON_IDS]);
  });

  it("references only snippets that exist, and shows each key line's snippet", () => {
    for (const lesson of COURSE_LESSON_CONTENT) {
      for (const { snippet } of [...lesson.code, ...lesson.sharedCode, ...lesson.keyLines]) {
        expect(Object.hasOwn(CODE_SNIPPETS, snippet), `${lesson.id}: ${snippet}`).toBe(true);
      }
      const shown = lesson.code.map((item) => item.snippet);
      for (const item of lesson.keyLines) expect(shown, `${lesson.id}: ${item.snippet}`).toContain(item.snippet);
    }
  });

  it("quotes every important line verbatim from its snippet", () => {
    for (const lesson of COURSE_LESSON_CONTENT) {
      for (const item of lesson.keyLines) {
        const lines = (CODE_SNIPPETS[item.snippet]?.code ?? "").split("\n").map((line) => line.trim());
        expect(lines, `${lesson.id}: ${item.line}`).toContain(item.line);
      }
    }
  });

  it("gives every lesson objectives, shapes, a worked example, common mistakes and related links", () => {
    for (const lesson of COURSE_LESSON_CONTENT) {
      expect(lesson.objectives.length, lesson.id).toBeGreaterThanOrEqual(3);
      expect(lesson.shapes.length, lesson.id).toBeGreaterThanOrEqual(2);
      expect(lesson.worked.length, lesson.id).toBeGreaterThanOrEqual(3);
      expect(lesson.mistakes.length, lesson.id).toBeGreaterThanOrEqual(3);
      expect(lesson.related.length, lesson.id).toBeGreaterThanOrEqual(1);
      for (const link of lesson.related) expect(link.href).toMatch(/^\/learn\/self-attention(\/experiment)?#[a-z-]+$/);
    }
  });

  it("has valid knowledge checks whose correct answer moves around", () => {
    for (const lesson of COURSE_LESSON_CONTENT) {
      expect(lesson.quiz.length, lesson.id).toBeGreaterThanOrEqual(4);
      for (const question of lesson.quiz) {
        expect(question.answer).toBeGreaterThanOrEqual(0);
        expect(question.answer).toBeLessThan(question.options.length);
        expect(question.options.filter((option, i) => question.options.indexOf(option) !== i), question.question).toEqual([]);
      }
      const positions = lesson.quiz.map((question) => question.answer);
      expect(positions.filter((p, i) => positions.indexOf(p) === i).length, lesson.id).toBeGreaterThanOrEqual(3);
    }
  });

  it("computes the worked examples with the library", () => {
    const byId = Object.fromEntries(COURSE_LESSON_CONTENT.map((lesson) => [lesson.id, lesson]));
    const result = (id: string, label: string) => byId[id]?.worked.find((row) => row.label === label)?.result;
    expect(result("data-types", "A ragged matrix")).toMatch(/^ragged-matrix/);
    expect(result("matrix-multiply", "(A·B)[0][0]")).toBe("58");
    expect(result("matrix-multiply", "[1 × 3] · [2 × 1]")).toMatch(/^shape-mismatch/);
    expect(result("query-key-value", "q for t₁")).toBe("[−2, 0, 2, 0]");
    expect(result("attention-scores", "S[1][2] vs S[2][1]")).toBe("2 and 4: not symmetric");
    expect(result("scaling", "default scale, dₖ = 4")).toBe("0.5");
    expect(result("softmax", "weights")).toBe("[0.0777, 0.5741, 0.3482]");
    expect(result("softmax", "softmax([−∞, −∞])")).toMatch(/^fully-masked/);
    expect(result("padding-mask", "findFullyMaskedRows")).toBe("[true, false, false]");
    expect(result("weighted-sum", "output")).toBe("[1.5, 2.75]");
    expect(result("scaled-dot-product", "O")).toBe(matrix(selfAttention(EXAMPLE_X, EXAMPLE_WEIGHTS).output));
    expect(result("self-attention", "with bv = [1, 1]")).toBe("[1, 4]");
    expect(result("edge-cases", "fullyMaskedRows")).toBe("[true, false, false]");
    expect(result("edge-cases", "attentionCost(3, 3, 4, 2)")).toBe("90 / 36 / 18");
  });
});
