import { describe, expect, it } from "vitest";
import { getModule } from "../module-registry";
import { MODULE_IDS } from "../modules";
import { countLessonWords, countWords, estimateReadingMinutes, getAllLessons, getLesson } from "./index";
import type { Lesson, TokenPiece } from "./types";

/** IDs used elsewhere on module pages; lesson anchors must not collide with them. */
const RESERVED_IDS = ["main-content", "workspace-drawer", "introduction", "objectives", "summary"];

const joinText = (pieces: readonly TokenPiece[]) =>
  pieces.filter((piece) => !piece.special).map((piece) => piece.text).join("");

describe.each(getAllLessons().map((lesson): [string, Lesson] => [lesson.moduleId, lesson]))(
  "lesson %s",
  (_id, lesson) => {
    it("belongs to a real module", () => {
      expect(getModule(lesson.moduleId)).toBeDefined();
    });

    it("has unique, URL-safe section anchors that don't clash with page IDs", () => {
      const ids = lesson.sections.map((section) => section.id);
      const duplicates = ids.filter((id, index) => ids.indexOf(id) !== index);
      expect(duplicates).toEqual([]);
      for (const id of ids) {
        expect(id).toMatch(/^[a-z0-9]+(-[a-z0-9]+)*$/);
        expect(RESERVED_IDS).not.toContain(id);
      }
    });

    it("has a summary and no empty sections", () => {
      expect(lesson.summary.length).toBeGreaterThan(0);
      for (const section of lesson.sections) expect(section.blocks.length).toBeGreaterThan(0);
    });

    it("keeps examples consistent with their source text", () => {
      for (const block of lesson.sections.flatMap((section) => section.blocks)) {
        if (block.type === "tokens") {
          expect(joinText(block.pieces)).toBe(block.source);
        }
        if (block.type === "pipeline") {
          for (const step of block.steps) {
            const output = step.output.kind === "text" ? step.output.value : joinText(step.output.pieces);
            expect(output, `pipeline step "${step.title}"`).toBe(block.source);
          }
        }
        if (block.type === "table") {
          for (const row of block.rows) expect(row).toHaveLength(block.columns.length);
        }
        if (block.type === "formula") {
          expect(block.expression.trim()).not.toBe("");
          expect(block.where.length, `formula "${block.caption}" defines its symbols`).toBeGreaterThan(0);
        }
        if (block.type === "matrix") {
          expect(block.rowLabels).toHaveLength(block.values.length);
          for (const row of block.values) expect(row).toHaveLength(block.columnLabels.length);
          for (const token of block.lookup ?? []) {
            // A lookup selects the row whose index is the token ID, and that row is labelled with the token.
            expect(block.rowLabels[token.id], `lookup of "${token.text}"`).toBe(token.text);
          }
        }
        if (block.type === "vectors") {
          const labels = block.points.map((point) => point.label);
          expect(labels.filter((label, index) => labels.indexOf(label) !== index)).toEqual([]);
          for (const arrow of block.arrows ?? []) {
            expect(labels).toContain(arrow.from);
            expect(labels).toContain(arrow.to);
          }
          for (const label of block.angle ?? []) expect(labels).toContain(label);
        }
        if (block.type === "heatmap") {
          expect(block.rowLabels).toHaveLength(block.values.length);
          for (const row of block.values) expect(row).toHaveLength(block.columnLabels.length);
          expect(block.range[0]).toBeLessThan(block.range[1]);
          expect(block.values.flat().every(Number.isFinite)).toBe(true);
        }
        if (block.type === "series") {
          expect(block.x.length).toBeGreaterThan(1);
          expect(block.series.length).toBeGreaterThan(0);
          for (const s of block.series) {
            expect(s.values, `series "${s.label}"`).toHaveLength(block.x.length);
            expect(s.values.every(Number.isFinite)).toBe(true);
          }
          const labels = block.series.map((s) => s.label);
          expect(labels.filter((label, index) => labels.indexOf(label) !== index)).toEqual([]);
        }
        if (block.type === "check") {
          expect(block.questions.length).toBeGreaterThan(0);
          for (const q of block.questions) {
            expect(Number.isInteger(q.answer) && q.answer >= 0 && q.answer < q.options.length, q.question).toBe(true);
            const repeated = q.options.filter((option, index) => q.options.indexOf(option) !== index);
            expect(repeated, `options of "${q.question}" are distinct`).toEqual([]);
            expect(q.explanation.trim()).not.toBe("");
          }
        }
        if (block.type === "flow") {
          // A flow alternates data and the step that transforms it: text → tokenizer → IDs → …
          expect(block.steps.length).toBeGreaterThan(1);
          block.steps.forEach((step, index) => {
            expect(step.label.trim()).not.toBe("");
            expect(step.kind).toBe(index % 2 === 0 ? "data" : "process");
          });
        }
      }
    });

    it("gives the same token the same ID everywhere in a block", () => {
      for (const block of lesson.sections.flatMap((section) => section.blocks)) {
        const pieceGroups =
          block.type === "tokens"
            ? [block.pieces]
            : block.type === "pipeline"
              ? block.steps.flatMap((s) => (s.output.kind === "pieces" ? [s.output.pieces] : []))
              : [];
        const withIds = pieceGroups.flat().filter((piece) => piece.id !== undefined);
        for (const piece of withIds) {
          const first = withIds.find((other) => other.text === piece.text);
          expect(piece.id, `token ${JSON.stringify(piece.text)}`).toBe(first?.id);
        }
      }
    });
  },
);

describe("lesson registry", () => {
  it("has Tokenization, Embeddings and Positional Encoding lessons and none for modules not yet written", () => {
    const written = ["tokenization", "embeddings", "positional-encoding"] as const;
    for (const id of written) expect(getLesson(id)?.moduleId).toBe(id);
    for (const id of MODULE_IDS.filter((id) => !written.some((w) => w === id))) {
      expect(getLesson(id)).toBeUndefined();
    }
  });
});

describe("reading time", () => {
  it("counts words separated by any whitespace", () => {
    expect(countWords("")).toBe(0);
    expect(countWords("  one two\nthree  ")).toBe(3);
  });

  it("rounds to whole minutes, minimum one", () => {
    const tiny: Lesson = {
      moduleId: "tokenization",
      sections: [{ id: "a", title: "A", blocks: [{ type: "paragraph", text: "Short." }] }],
      summary: ["Done."],
    };
    expect(estimateReadingMinutes(tiny)).toBe(1);
    const words = Array.from({ length: 1000 }, () => "word").join(" ");
    expect(estimateReadingMinutes(tiny, [words])).toBe(5);
  });

  it("counts visible token chips and pipeline outputs, but not token IDs", () => {
    const lesson: Lesson = {
      moduleId: "tokenization",
      summary: [],
      sections: [
        {
          id: "a",
          title: "Title", // 1
          blocks: [
            {
              type: "tokens",
              caption: "Caption", // 1
              source: "Hi there", // 2
              pieces: [
                { text: "Hi", id: 101 }, // 1, ID ignored
                { text: " there", id: 202 }, // 1, ID ignored
              ],
            },
            {
              type: "pipeline",
              caption: "Flow", // 1
              source: "Hi there",
              steps: [
                { title: "Raw", description: "As typed.", output: { kind: "text", value: "Hi there" } }, // 1 + 2 + 2
                {
                  title: "Split", // 1
                  description: "Into pieces.", // 2
                  output: {
                    kind: "pieces",
                    pieces: [{ text: "<bos>", id: 1, special: true }, { text: "Hi", id: 101 }, { text: " there", id: 202 }], // 3
                  },
                },
              ],
            },
          ],
        },
      ],
    };
    // title 1 + tokens (1 + 2 + 2) + pipeline caption 1 + step 1 (1 + 2 + 2) + step 2 (1 + 2 + 3) = 18
    expect(countLessonWords(lesson)).toBe(18);
  });

  it("counts flow captions and stage labels, but not example details such as IDs", () => {
    const lesson: Lesson = {
      moduleId: "tokenization",
      summary: [],
      sections: [
        {
          id: "a",
          title: "Title", // 1
          blocks: [
            {
              type: "flow",
              caption: "Text to vectors", // 3
              steps: [
                { label: "Token IDs", kind: "data", detail: "17, 942" }, // 2, detail ignored
                { label: "Embedding lookup", kind: "process" }, // 2
              ],
            },
          ],
        },
      ],
    };
    expect(countLessonWords(lesson)).toBe(8);
  });
});

describe("related links", () => {
  it("point at real Positional Encoding explorers", async () => {
    const { getLesson } = await import("./index");
    const { EXPLORERS } = await import("../../components/experiments/positional-encoding/explorers");
    const lesson = getLesson("positional-encoding");
    const links = (lesson?.sections ?? []).flatMap((section) => section.blocks).flatMap((block) => (block.type === "related" ? block.items : []));
    expect(links.length).toBeGreaterThanOrEqual(8);
    const explorerIds: readonly string[] = EXPLORERS.map((explorer) => explorer.id);
    for (const explorer of explorerIds) expect(links.some((link) => link.href.endsWith(`#${explorer}`)), explorer).toBe(true);
    for (const link of links) {
      const [path, anchor = ""] = link.href.split("#");
      expect(link.kind).toBe("experiment");
      expect(path).toBe("/learn/positional-encoding/experiment");
      expect(explorerIds, link.href).toContain(anchor);
    }
  });

  it("hide Positional Encoding Experiment links while the Experiment is unavailable", async () => {
    const { getLesson } = await import("./index");
    const { getExperienceStatus, isHrefAvailable } = await import("../module-registry");
    const lesson = getLesson("positional-encoding");
    const links = (lesson?.sections ?? []).flatMap((section) => section.blocks).flatMap((block) => (block.type === "related" ? block.items : []));
    const available = getExperienceStatus("positional-encoding", "experiment") === "available";
    for (const link of links) expect(isHrefAvailable(link.href), link.href).toBe(available);
  });

  it("point at real Embeddings experience pages and anchors", async () => {
    const { getLesson } = await import("./index");
    const lesson = getLesson("embeddings");
    const links = (lesson?.sections ?? []).flatMap((section) => section.blocks).flatMap((block) => (block.type === "related" ? block.items : []));
    expect(links.length).toBeGreaterThanOrEqual(10);
    const experimentTabs = ["lookup", "matrix-size", "similarity", "vectors-3d", "vectors-4d", "tesseract"];
    const implementLessons = ["vectors", "embedding-matrix", "embedding-lookup", "similarity", "training", "positions", "pipeline"];
    for (const link of links) {
      const [path, anchor = ""] = link.href.split("#");
      if (link.kind === "experiment") {
        expect(path).toBe("/learn/embeddings/experiment");
        expect(experimentTabs, link.href).toContain(anchor);
      } else {
        expect(path).toBe("/learn/embeddings/implement");
        expect(implementLessons, link.href).toContain(anchor);
      }
    }
  });
});
