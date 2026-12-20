/**
 * Transformer Blocks as one module: Learn, Experiment and Implement are published and link to each
 * other only through targets that exist, and they share the worked example.
 */
import { describe, expect, it } from "vitest";
import { TB_EXPLORERS } from "../components/experiments/transformer-blocks/explorers";
import { INITIAL_COMPARE, compareView } from "../components/experiments/transformer-blocks/state";
import { transformerBlock } from "../lib/transformer/block";
import { TB_LESSONS } from "./implement/transformer-blocks/lessons";
import { transformerBlocksLesson } from "./lessons/transformer-blocks";
import { getAdjacentModules, getExperienceStatus } from "./module-registry";
import { PARAMS } from "./transformer-blocks/lesson-figures";
import { BLOCK_X } from "./transformer-blocks/example-data";

const LEARN = "/learn/transformer-blocks";
const sections = transformerBlocksLesson.sections.map((s) => s.id);
const explorers: string[] = TB_EXPLORERS.map((e) => e.id);
const lessons: string[] = TB_LESSONS.map((l) => l.id);
const resolves = (href: string) => {
  const [path, hash = ""] = href.split("#");
  if (path === LEARN) return hash === "" || sections.includes(hash);
  if (path === `${LEARN}/experiment`) return explorers.includes(hash);
  if (path === `${LEARN}/implement`) return lessons.includes(hash);
  return false;
};

describe("Transformer Blocks integration", () => {
  it("publishes all three experiences", () => {
    for (const e of ["learn", "experiment", "implement"] as const) expect(getExperienceStatus("transformer-blocks", e)).toBe("available");
  });

  it("links from Learn to every explorer and to Implement lessons, all resolving", () => {
    const hrefs = transformerBlocksLesson.sections.flatMap((s) => s.blocks.flatMap((b) => (b.type === "related" ? b.items.map((i) => i.href) : [])));
    for (const href of hrefs) expect(resolves(href), href).toBe(true);
    for (const id of explorers) expect(hrefs, id).toContain(`${LEARN}/experiment#${id}`);
    expect(hrefs.filter((h) => h.includes("/implement#")).length).toBeGreaterThanOrEqual(10);
  });

  it("uses the same worked example in the lesson figures and the lab", () => {
    const lab = compareView(INITIAL_COMPARE);
    expect(lab.ok && lab.value.pre.output).toEqual(transformerBlock(BLOCK_X, PARAMS, "pre").output);
  });

  it("sits between Multi-Head Attention and Transformer Architectures", () => {
    const { previous, next } = getAdjacentModules("transformer-blocks");
    expect([previous?.id, next?.id]).toEqual(["multi-head-attention", "transformer-architectures"]);
  });
});
