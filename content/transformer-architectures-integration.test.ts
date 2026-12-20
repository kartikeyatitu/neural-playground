/**
 * Transformer Architectures as one module: Learn, Experiment and Implement are published, link to
 * each other only through targets that exist, and run the same synthetic model.
 */
import { describe, expect, it } from "vitest";
import { TA_EXPLORERS } from "../components/experiments/transformer-architectures/explorers";
import { INITIAL_CROSS, INITIAL_FORWARD, crossView, encDecView } from "../components/experiments/transformer-architectures/state";
import { crossAttention, crossMask, embedTokens, encoderDecoderForward, encoderForward } from "../lib/architectures/architectures";
import { TA_LESSONS } from "./implement/transformer-architectures/lessons";
import { transformerArchitecturesLesson } from "./lessons/transformer-architectures";
import { getAdjacentModules, getExperienceStatus } from "./module-registry";
import { CONFIG, EMBEDDINGS, EXAMPLE_SOURCE, EXAMPLE_SOURCE_REAL, EXAMPLE_TARGET, MODEL, ids } from "./transformer-architectures/model-data";

const LEARN = "/learn/transformer-architectures";
const sections = transformerArchitecturesLesson.sections.map((s) => s.id);
const explorers: string[] = TA_EXPLORERS.map((e) => e.id);
const lessons: string[] = TA_LESSONS.map((l) => l.id);
const resolves = (href: string) => {
  const [path, hash = ""] = href.split("#");
  if (path === LEARN) return hash === "" || sections.includes(hash);
  if (path === `${LEARN}/experiment`) return explorers.includes(hash);
  if (path === `${LEARN}/implement`) return lessons.includes(hash);
  return false;
};

describe("Transformer Architectures integration", () => {
  it("publishes all three experiences", () => {
    for (const e of ["learn", "experiment", "implement"] as const) expect(getExperienceStatus("transformer-architectures", e)).toBe("available");
  });

  it("links from Learn to every explorer and to Implement lessons, all resolving", () => {
    const hrefs = transformerArchitecturesLesson.sections.flatMap((s) => s.blocks.flatMap((b) => (b.type === "related" ? b.items.map((i) => i.href) : [])));
    for (const href of hrefs) expect(resolves(href), href).toBe(true);
    for (const id of explorers) expect(hrefs, id).toContain(`${LEARN}/experiment#${id}`);
    expect(hrefs.filter((h) => h.includes("/implement#")).length).toBeGreaterThanOrEqual(8);
  });

  it("runs the same model and example in the lab as in the library", () => {
    const src = ids(EXAMPLE_SOURCE);
    const tgt = ids(EXAMPLE_TARGET);
    const cross = crossView(INITIAL_CROSS);
    const layer = MODEL.decoder[0];
    if (!layer) throw new Error("missing decoder layer");
    const expected = crossAttention(embedTokens(tgt, EMBEDDINGS), encoderForward(src, EXAMPLE_SOURCE_REAL, MODEL).output, layer.crossAttention.weights, CONFIG, crossMask(tgt.length, EXAMPLE_SOURCE_REAL));
    expect(cross.ok && cross.value.result.output).toEqual(expected.output);
    const forward = encDecView(INITIAL_FORWARD);
    expect(forward.ok && forward.value.run.logits).toEqual(encoderDecoderForward(src, EXAMPLE_SOURCE_REAL, tgt, MODEL).logits);
  });

  it("sits between Transformer Blocks and LLM Inference", () => {
    const { previous, next } = getAdjacentModules("transformer-architectures");
    expect([previous?.id, next?.id]).toEqual(["transformer-blocks", "llm-inference"]);
  });
});
