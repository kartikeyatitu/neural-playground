/**
 * LLM Inference as one module: Learn, Experiment and Implement are published, link to each other
 * only through targets that exist, and run the same model, prompt and decoding rules.
 */
import { describe, expect, it } from "vitest";
import { LI_EXPLORERS } from "../components/experiments/llm-inference/explorers";
import { INITIAL_CACHE, INITIAL_SOFTMAX, cacheView, softmaxView } from "../components/experiments/llm-inference/state";
import { decoderOnlyForward } from "../lib/architectures/architectures";
import { generate } from "../lib/inference/generate";
import { logitsToProbabilities } from "../lib/inference/sampling";
import { LI_LESSONS } from "./implement/llm-inference/lessons";
import { llmInferenceLesson } from "./lessons/llm-inference";
import { CACHE_RUN, P_ALL } from "./llm-inference/lesson-figures";
import { EOS, MODEL, NEXT_LOGITS, PROMPT, decoding } from "./llm-inference/example-data";
import { getAdjacentModules, getExperienceStatus } from "./module-registry";

const LEARN = "/learn/llm-inference";
const sections = llmInferenceLesson.sections.map((s) => s.id);
const explorers: string[] = LI_EXPLORERS.map((e) => e.id);
const lessons: string[] = LI_LESSONS.map((l) => l.id);
const resolves = (href: string) => {
  const [path, hash = ""] = href.split("#");
  if (path === LEARN) return hash === "" || sections.includes(hash);
  if (path === `${LEARN}/experiment`) return explorers.includes(hash);
  if (path === `${LEARN}/implement`) return lessons.includes(hash);
  return false;
};

describe("LLM Inference integration", () => {
  it("publishes all three experiences, with 15 Learn sections, 7 explorers and 12 Implement lessons", () => {
    for (const e of ["learn", "experiment", "implement"] as const) expect(getExperienceStatus("llm-inference", e)).toBe("available");
    expect([sections.length, explorers.length, lessons.length - 1]).toEqual([15, 7, 12]);
  });

  it("links from Learn to every explorer and to Implement lessons, all resolving", () => {
    const hrefs = llmInferenceLesson.sections.flatMap((s) => s.blocks.flatMap((b) => (b.type === "related" ? b.items.map((i) => i.href) : [])));
    for (const href of hrefs) expect(resolves(href), href).toBe(true);
    for (const id of explorers) expect(hrefs, id).toContain(`${LEARN}/experiment#${id}`);
    expect(hrefs.filter((h) => h.includes("/implement#")).length).toBeGreaterThanOrEqual(12);
  });

  it("reuses the Module 07 decoder-only model for its logits", () => {
    expect(NEXT_LOGITS).toEqual(decoderOnlyForward(PROMPT, MODEL).logits[PROMPT.length - 1]);
    expect(P_ALL).toEqual(logitsToProbabilities(NEXT_LOGITS));
  });

  it("shows the same numbers in the lesson figures and the lab", () => {
    const lab = softmaxView(INITIAL_SOFTMAX);
    if (!lab.ok) throw new Error(lab.message);
    lab.value.p1.forEach((p, i) => expect(Math.abs(p - (P_ALL[i] ?? 0))).toBeLessThan(0.005)); // the lab's preset rounds logits to 2 decimals
    const cache = cacheView(INITIAL_CACHE);
    expect(cache.ok && cache.value.generated).toEqual(CACHE_RUN.generated);
  });

  it("generates identically with and without the cache for the lesson's settings", () => {
    const run = (cache: boolean) => generate(PROMPT, MODEL, { decoding: decoding({ kind: "sample", temperature: 1.5 }), maxNewTokens: 10, seed: 3, cache, eosToken: EOS }).generated;
    expect(run(true)).toEqual(run(false));
  });

  it("is the last LLM Fundamentals module, after Transformer Architectures and before Prompt Fundamentals", () => {
    const { previous, next } = getAdjacentModules("llm-inference");
    expect([previous?.id, next?.id]).toEqual(["transformer-architectures", "prompt-fundamentals"]);
  });
});
