import { describe, expect, it } from "vitest";
import { PT_EXPLORERS, partForHash, ptExplorerForHash } from "../../components/experiments/prompting-techniques/explorers";
import { CHAINING_PARTS } from "../../lib/prompting/chaining-state";
import { REASONING_PARTS } from "../../lib/prompting/reasoning-state";
import { promptingTechniquesLesson as lesson } from "./prompting-techniques";
import type { LessonBlock } from "./types";

/** The major techniques, each of which must follow the full technique layout. */
const TECHNIQUES = ["one-and-few-shot", "role-prompting", "contrastive-examples", "decision-rules", "delimiters", "chain-of-thought", "task-decomposition", "self-consistency", "generate-and-verify", "critique-and-refinement", "prompt-chaining"];

const kinds = (blocks: readonly LessonBlock[]) => blocks.flatMap((b) => (b.type === "prompting" ? [b.figure.kind] : []));
const text = (blocks: readonly LessonBlock[]) => blocks.flatMap((b) => (b.type === "paragraph" ? [b.text] : b.type === "callout" ? [b.title, b.text] : b.type === "list" ? b.items : [])).join(" ");

describe("Prompting Techniques lesson", () => {
  it("has the six approved chapters in order", () => {
    expect(lesson.chapters?.map((c) => c.title)).toEqual(["Fundamentals", "Learning from examples", "Instructions and boundaries", "Reasoning", "Reliability", "Introduction to prompt chaining"]);
  });

  it("keeps the section anchors other pages link to", () => {
    const ids = lesson.sections.map((s) => s.id);
    for (const id of ["one-and-few-shot", "conflicting-examples", "generate-and-verify"]) expect(ids).toContain(id);
  });

  it.each(TECHNIQUES)("%s: problem, before-and-after prompts, a diagram, a profile and a knowledge check", (id) => {
    const section = lesson.sections.find((s) => s.id === id);
    expect(section, id).toBeDefined();
    const blocks = section?.blocks ?? [];
    expect(text(blocks)).toMatch(/The problem:/);
    const figureKinds = kinds(blocks);
    expect(figureKinds.some((k) => k === "promptVariants" || k === "shotSpectrum"), `${id} before/after`).toBe(true);
    expect(figureKinds.filter((k) => k !== "profile").length, `${id} figures`).toBeGreaterThanOrEqual(1);
    expect(figureKinds, id).toContain("profile");
    expect(blocks.some((b) => b.type === "check"), `${id} check`).toBe(true);
  });

  it("states the conceptual corrections", () => {
    const all = lesson.sections.map((s) => text(s.blocks)).join(" ");
    for (const claim of [/during ordinary inference the trained weights are fixed/i, /This is not a change to the prompt text/, /does not have to use different information/, /not access to the model's reasoning/]) {
      expect(claim.test(all), String(claim)).toBe(true);
    }
  });

  it("varies the position of correct answers across knowledge checks", () => {
    const answers = lesson.sections.flatMap((s) => s.blocks.flatMap((b) => (b.type === "check" ? b.questions.map((q) => q.answer) : [])));
    expect(answers.length).toBeGreaterThanOrEqual(15);
    for (const position of [0, 1, 2, 3]) expect(answers, `answer position ${position}`).toContain(position);
  });

  it("links every Experiment section to a real explorer and part, and reaches all eight explorers", () => {
    const links = lesson.sections.flatMap((sec) => sec.blocks.flatMap((b) => (b.type === "related" ? b.items : []))).filter((l) => l.kind === "experiment");
    const reached: string[] = [];
    for (const { href } of links) {
      const [path, hash = ""] = href.split("#");
      expect(path).toBe("/learn/prompting-techniques/experiment");
      const [id = "", part] = hash.split(".");
      expect(ptExplorerForHash(hash).id, href).toBe(id);
      if (id === "reasoning") expect(partForHash(hash, REASONING_PARTS), href).toBe(part);
      else if (id === "chaining") expect(partForHash(hash, CHAINING_PARTS), href).toBe(part);
      else expect(part, href).toBeUndefined();
      reached.push(id);
    }
    for (const e of PT_EXPLORERS) expect(reached, e.id).toContain(e.id);
    for (const id of ["decision-rules", "chain-of-thought", "verifiable-working", "self-consistency", "prompt-chaining", "cot-vs-chaining"]) {
      const section = lesson.sections.find((s) => s.id === id);
      expect(section?.blocks.some((b) => b.type === "related"), id).toBe(true);
    }
  });
});
