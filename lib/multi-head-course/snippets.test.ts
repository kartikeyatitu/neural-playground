import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { CODE_SNIPPETS } from "../../content/implement/multi-head-attention/code-snippets.generated";
import { MULTI_HEAD_COURSE_LESSON_IDS, MULTI_HEAD_EXERCISES } from "./registry";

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
  "lib/attention/multi-head.ts",
  "lib/attention/multi-head-cost.ts",
  "lib/attention/projection.ts",
  "lib/attention/scaled-dot-product.ts",
  "lib/attention/masks.ts",
  "lib/attention/self-attention.ts",
  "lib/attention/softmax.ts",
  "lib/multi-head-course/candidates.ts",
];

describe("code shown on the Multi-Head Attention Implement page", () => {
  it("matches the source files exactly (run `npm run snippets` if this fails)", () => {
    for (const [name, snippet] of Object.entries(CODE_SNIPPETS)) {
      const source = readFileSync(snippet.file, "utf8");
      expect(extractRegions(source)[name] ?? extractFunction(source, name), name).toBe(snippet.code);
    }
  });

  it("includes every region of the course source", () => {
    for (const file of REGION_FILES) {
      for (const name of Object.keys(extractRegions(readFileSync(file, "utf8")))) expect(Object.hasOwn(CODE_SNIPPETS, name), `${file}: ${name}`).toBe(true);
    }
  });

  it("shows the library's multi-head functions themselves, not course copies", () => {
    for (const name of ["split-heads", "concatenate-heads", "head-weights", "multi-head-attention", "multi-head-attention-cost", "multi-head-memory-estimate"]) {
      expect(CODE_SNIPPETS[name]?.file, name).toMatch(/^lib\/attention\//);
    }
  });

  it("has the source of every exercise candidate", () => {
    for (const id of MULTI_HEAD_COURSE_LESSON_IDS) {
      for (const candidate of MULTI_HEAD_EXERCISES[id].candidates) expect(CODE_SNIPPETS[candidate.snippet]?.file, `${id}: ${candidate.snippet}`).toBe("lib/multi-head-course/candidates.ts");
    }
  });
});
