import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { CODE_SNIPPETS } from "../../content/implement/embeddings/code-snippets.generated";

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

describe("code shown on the Embeddings Implement page", () => {
  it("matches the source files exactly (run `npm run snippets` if this fails)", () => {
    for (const [name, snippet] of Object.entries(CODE_SNIPPETS)) {
      const source = readFileSync(snippet.file, "utf8");
      const fromSource = extractRegions(source)[name] ?? extractFunction(source, name);
      expect(fromSource, name).toBe(snippet.code);
    }
  });

  it("includes every region of the course source", () => {
    for (const file of ["vectors", "matrix", "lookup", "similarity", "train", "pipeline", "candidates"]) {
      for (const name of Object.keys(extractRegions(readFileSync(`lib/embeddings-course/${file}.ts`, "utf8")))) {
        expect(Object.hasOwn(CODE_SNIPPETS, name), `${file}: ${name}`).toBe(true);
      }
    }
  });

  it("has a snippet for every exercise candidate", async () => {
    const { EXERCISES } = await import("./registry");
    for (const exercise of Object.values(EXERCISES)) {
      for (const candidate of exercise.candidates) expect(Object.hasOwn(CODE_SNIPPETS, candidate.snippet), candidate.snippet).toBe(true);
    }
  });

  it("shows the shared arithmetic the course relies on, not a copy of it", () => {
    expect(CODE_SNIPPETS.dot?.file).toBe("lib/embeddings/vector-math.ts");
    expect(CODE_SNIPPETS.norm?.file).toBe("lib/embeddings/vector-math.ts");
    expect(CODE_SNIPPETS.validatePair?.file).toBe("lib/embeddings/similarity.ts");
  });
});

describe("lesson content", () => {
  it("references only snippets that exist", async () => {
    const { VECTORS_LESSON } = await import("../../content/implement/embeddings/lessons");
    for (const { snippet } of [...VECTORS_LESSON.code, ...VECTORS_LESSON.sharedCode]) {
      expect(Object.hasOwn(CODE_SNIPPETS, snippet), snippet).toBe(true);
    }
  });

  it("computes the worked example: dimensions 2 and 2, dot product 6, magnitudes √10", async () => {
    const { VECTORS_LESSON } = await import("../../content/implement/embeddings/lessons");
    expect(VECTORS_LESSON.worked.map((row) => row.result)).toEqual(["2", "2", "6", "≈ 3.162", "≈ 3.162"]);
    expect(Math.sqrt(10).toFixed(3)).toBe("3.162");
  });

  it("has well-formed quiz questions", async () => {
    const { VECTORS_LESSON } = await import("../../content/implement/embeddings/lessons");
    for (const question of VECTORS_LESSON.quiz) {
      expect(question.options[question.answer], question.question).toBeDefined();
      expect(question.options.filter((o, i) => question.options.indexOf(o) !== i)).toEqual([]);
    }
  });

  it("lists the course lessons in navigator order, with unique IDs", async () => {
    const { COURSE_LESSONS, EMBEDDINGS_LESSON_IDS } = await import("../../content/implement/embeddings/lessons");
    expect(COURSE_LESSONS.map((lesson) => lesson.id)).toEqual([...EMBEDDINGS_LESSON_IDS]);
  });
});

describe("lessons 2–7 content", () => {
  it("covers every exercise lesson once, in course order, with existing snippets", async () => {
    const { COURSE_LESSON_CONTENT } = await import("../../content/implement/embeddings/course-lessons");
    const { COURSE_LESSONS } = await import("../../content/implement/embeddings/lessons");
    expect(COURSE_LESSON_CONTENT.map((l) => l.id)).toEqual(COURSE_LESSONS.map((l) => l.id).slice(2));
    for (const lesson of COURSE_LESSON_CONTENT) {
      for (const { snippet } of [...lesson.code, ...lesson.sharedCode]) expect(Object.hasOwn(CODE_SNIPPETS, snippet), `${lesson.id}: ${snippet}`).toBe(true);
      expect(lesson.objectives.length).toBeGreaterThan(0);
      expect(lesson.worked.length).toBeGreaterThan(0);
      expect(lesson.related.length).toBeGreaterThan(0);
      for (const q of lesson.quiz) expect(q.options[q.answer], q.question).toBeDefined();
    }
  });

  it("computes its worked examples (values checked by hand)", async () => {
    const { COURSE_LESSON_CONTENT } = await import("../../content/implement/embeddings/course-lessons");
    const result = (id: string, label: string) => COURSE_LESSON_CONTENT.find((l) => l.id === id)?.worked.find((w) => w.label === label)?.result;
    expect(result("embedding-matrix", "Example table")).toBe("28 parameters");
    expect(result("embedding-matrix", "Its memory, FP32")).toBe("153.6 MB");
    expect(result("embedding-lookup", "tokenIds")).toBe("[1, 2, 6, 1, 3]");
    expect(result("similarity", "cos(cat, dog)")).toBe("0.979");
    expect(result("training", "p(sat) before")).toBe("0.668");
    expect(result("training", "loss after")).toBe("0.305");
    expect(result("positions", "x₀ = the + P[0]")).toBe("[0.15, −0.30, 0.30, 0.00]");
    expect(result("pipeline", "cos(the₀, the₃) after")).toBe("0.906");
  });
});
