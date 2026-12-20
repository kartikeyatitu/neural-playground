/**
 * Multi-Head Attention as one module: the Learn lesson, the Experiment lab and the Implement course
 * link to each other by URL fragment. Every link must name a section, explorer or lesson that exists,
 * and the three experiences must use the same worked example.
 */
import { describe, expect, it } from "vitest";
import { MULTI_HEAD_EXPLORERS } from "../components/experiments/multi-head-attention/explorers";
import { INITIAL_PIPELINE_STATE, pipelineView } from "../components/experiments/multi-head-attention/pipeline-state";
import { MULTI_HEAD_LESSON_CONTENT } from "./implement/multi-head-attention/course-lessons";
import { MULTI_HEAD_LESSONS } from "./implement/multi-head-attention/lessons";
import { multiHeadAttentionLesson } from "./lessons/multi-head-attention";
import { getAdjacentModules, getExperienceStatus } from "./module-registry";
import { MULTI_HEAD_CONFIG, MULTI_HEAD_WEIGHTS, MULTI_HEAD_X } from "./multi-head-attention/example-data";
import { multiHeadAttention } from "../lib/attention/multi-head";
import { MULTI_HEAD_COURSE_TESTS } from "../lib/multi-head-course/registry";

const LEARN = "/learn/multi-head-attention";
const EXPERIMENT = `${LEARN}/experiment`;
const IMPLEMENT = `${LEARN}/implement`;

const sectionIds = multiHeadAttentionLesson.sections.map((section) => section.id);
const explorerIds: string[] = MULTI_HEAD_EXPLORERS.map((explorer) => explorer.id);
const lessonIds: string[] = MULTI_HEAD_LESSONS.map((lesson) => lesson.id);

function resolves(href: string): boolean {
  const [path, fragment = ""] = href.split("#");
  if (path === LEARN) return fragment === "" || sectionIds.includes(fragment);
  if (path === EXPERIMENT) return fragment === "" || explorerIds.includes(fragment);
  if (path === IMPLEMENT) return fragment === "" || lessonIds.includes(fragment);
  // Links to earlier modules' labs are allowed; they must be published.
  return /^\/learn\/(self-attention|positional-encoding)\/(experiment|implement)#[\w-]+$/.test(href);
}

const learnLinks = multiHeadAttentionLesson.sections.flatMap((section) => section.blocks.flatMap((block) => (block.type === "related" ? block.items.map((item) => item.href) : [])));

describe("Multi-Head Attention integration", () => {
  it("publishes all three experiences", () => {
    for (const experience of ["learn", "experiment", "implement"] as const) expect(getExperienceStatus("multi-head-attention", experience), experience).toBe("available");
  });

  it("links from Learn to every explorer and only to targets that exist", () => {
    for (const href of learnLinks) expect(resolves(href), href).toBe(true);
    for (const id of explorerIds) expect(learnLinks, id).toContain(`${EXPERIMENT}#${id}`);
    expect(learnLinks.filter((href) => href.startsWith(IMPLEMENT)).length).toBeGreaterThanOrEqual(8);
  });

  it("links from every Implement lesson only to Learn sections and explorers that exist", () => {
    for (const lesson of MULTI_HEAD_LESSON_CONTENT) for (const link of lesson.related) expect(resolves(link.href), `${lesson.id}: ${link.href}`).toBe(true);
  });

  it("uses the same worked example in all three experiences", () => {
    const lesson = multiHeadAttention(MULTI_HEAD_X, MULTI_HEAD_WEIGHTS, MULTI_HEAD_CONFIG);
    const lab = pipelineView(INITIAL_PIPELINE_STATE);
    expect(lab.ok && lab.value.result.output).toEqual(lesson.output);
    const causalTest = MULTI_HEAD_COURSE_TESTS["complete-layer"][0];
    expect(causalTest?.run()).toEqual(multiHeadAttention(MULTI_HEAD_X, MULTI_HEAD_WEIGHTS, MULTI_HEAD_CONFIG, { causal: true }).output[0]);
  });

  it("sits between Self-Attention and Transformer Blocks", () => {
    const { previous, next } = getAdjacentModules("multi-head-attention");
    expect(previous?.id).toBe("self-attention");
    expect(next?.id).toBe("transformer-blocks");
  });

  it("gives the Implement course five chapters", () => {
    const chapters = MULTI_HEAD_LESSONS.map((lesson) => lesson.chapter).filter((chapter): chapter is string => chapter !== undefined);
    expect(chapters.filter((chapter, i) => chapters.indexOf(chapter) === i)).toHaveLength(5);
  });
});
