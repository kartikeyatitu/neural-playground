import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { CODE_SNIPPETS } from "../../content/implement/positional-encoding/code-snippets.generated";
import { COURSE_LESSON_CONTENT } from "../../content/implement/positional-encoding/course-lessons";
import { COURSE_LESSON_IDS, EXERCISES } from "./registry";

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
  "lib/positional/vectors.ts",
  "lib/positional/sinusoidal.ts",
  "lib/positional/learned.ts",
  "lib/positional/rope.ts",
  "lib/positional/pipeline.ts",
  "lib/positional-course/candidates.ts",
];

describe("code shown on the Positional Encoding Implement page", () => {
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
    expect(CODE_SNIPPETS["sinusoidal-encoding"]?.file).toBe("lib/positional/sinusoidal.ts");
    expect(CODE_SNIPPETS["encoding-matrix"]?.file).toBe("lib/positional/sinusoidal.ts");
    expect(CODE_SNIPPETS["add-position-to-embedding"]?.file).toBe("lib/positional/learned.ts");
    expect(CODE_SNIPPETS["add-positional-encodings"]?.file).toBe("lib/positional/vectors.ts");
  });

  it("has a snippet for every exercise candidate", () => {
    for (const exercise of Object.values(EXERCISES)) {
      for (const candidate of exercise.candidates) expect(Object.hasOwn(CODE_SNIPPETS, candidate.snippet), candidate.snippet).toBe(true);
    }
  });
});

describe("lesson content", () => {
  it("references only snippets that exist", () => {
    for (const lesson of COURSE_LESSON_CONTENT) {
      for (const { snippet } of [...lesson.code, ...lesson.sharedCode, ...lesson.keyLines]) {
        expect(Object.hasOwn(CODE_SNIPPETS, snippet), `${lesson.id}: ${snippet}`).toBe(true);
      }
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

  it("shows each key line's snippet in the lesson's code", () => {
    for (const lesson of COURSE_LESSON_CONTENT) {
      const shown = lesson.code.map((item) => item.snippet);
      for (const item of lesson.keyLines) expect(shown, `${lesson.id}: ${item.snippet}`).toContain(item.snippet);
    }
  });

  it("has valid knowledge checks", () => {
    for (const lesson of COURSE_LESSON_CONTENT) {
      expect(lesson.quiz.length, lesson.id).toBeGreaterThanOrEqual(4);
      for (const question of lesson.quiz) {
        expect(question.answer).toBeGreaterThanOrEqual(0);
        expect(question.answer).toBeLessThan(question.options.length);
        expect(question.options.filter((option, i) => question.options.indexOf(option) !== i), question.question).toEqual([]);
      }
    }
  });

  it("keeps each question's meaning while varying where the correct answer sits", () => {
    for (const lesson of COURSE_LESSON_CONTENT) {
      const positions = lesson.quiz.map((question) => question.answer);
      expect(positions.filter((p, i) => positions.indexOf(p) === i).length, lesson.id).toBeGreaterThanOrEqual(3);
    }
    const first = COURSE_LESSON_CONTENT.find((lesson) => lesson.id === "sinusoidal")?.quiz[1];
    expect(first?.options[first.answer]).toBe("[0, 1, 0, 1, 0, 1]");
  });

  it("computes the worked examples from the lesson code", () => {
    const byId = Object.fromEntries(COURSE_LESSON_CONTENT.map((lesson) => [lesson.id, lesson]));
    const result = (id: string, label: string) => byId[id]?.worked.find((row) => row.label === label)?.result;
    expect(result("position-vectors", "positionIndices(5)")).toBe("[0, 1, 2, 3, 4]");
    expect(result("position-vectors", "createPositionVector([0.05, 0, 0.1], 4)")).toMatch(/^length-mismatch/);
    expect(result("sinusoidal", "PE(2), d_model = 4")).toBe("[0.9093, −0.4161, 0.0200, 0.9998]");
    expect(result("encoding-matrix", "Shape")).toBe("6 × 8");
    expect(result("encoding-matrix", "Cell [5][3]")).toBe("0.877583");
    expect(result("adding-positions", "“the” at 0 and 3")).toBe("different inputs");
    expect(result("learned-positions", "“the” at 0 and 3")).toBe("different inputs");
    expect(result("learned-positions", "Rows 0, 2, 3, 4, 5 after the update")).toBe("unchanged");
    expect(result("learned-positions", "lookupPosition(P, 6)")).toMatch(/^too-long/);
    expect(result("learned-positions", "A table for 1,024 positions, d_model = 768")).toBe("786,432 parameters");
    expect(result("rotation", "x′")).toBe("1.27574");
    expect(result("rotation", "Rotate by 0.5, then by −0.5")).toBe("(2, 1)");
    expect(result("rotation", "Dot product with (−1, 3)")).toBe("1");
    expect(result("rope", "Pair 1 (dims 2, 3)")).toBe("[0.329908, 0.625428]");
    expect(result("rope", "Split-half layout")).toBe("the same numbers, reordered");
    expect(result("rope-query-key", "q′ · k′")).toBe("−1.3765");
    expect(result("rope-query-key", "Same offset at (0, 3)")).toMatch(/the same$/);
    expect(result("relative-position", "scoresMatch(…)")).toBe("true");
    expect(result("relative-position", "score(0, 6)")).toMatch(/different$/);
    expect(result("pipeline", "Token IDs")).toBe("[0, 1, 2, 0, 3]");
    expect(result("pipeline", "q[1] = X[1] W_Q, RoPE")).toBe("[0.3600, 0.3100]");
  });

  it("shows identical “the” score rows only when there is no position information", () => {
    const table = COURSE_LESSON_CONTENT.find((lesson) => lesson.id === "pipeline")?.workedFigures?.find((figure) => figure.kind === "table");
    const lastColumn = table?.kind === "table" ? table.rows.map((row) => row[row.length - 1]) : [];
    expect(lastColumn).toEqual(["identical", "different", "different", "different"]);
  });

  it("covers every course lesson, in course order", () => {
    expect(COURSE_LESSON_CONTENT.map((lesson) => lesson.id)).toEqual([...COURSE_LESSON_IDS]);
  });
});
