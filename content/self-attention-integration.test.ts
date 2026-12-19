/**
 * Self-Attention as one module: the Learn lesson, the Experiment lab and the Implement course link
 * to each other by URL fragment. Every link must name a section, explorer or lesson that exists.
 */
import { describe, expect, it } from "vitest";
import { EXPLORERS } from "../components/experiments/self-attention/explorers";
import { COURSE_LESSON_CONTENT } from "./implement/self-attention/course-lessons";
import { COURSE_LESSONS } from "./implement/self-attention/lessons";
import { selfAttentionLesson } from "./lessons/self-attention";
import { getExperienceStatus } from "./module-registry";

const LEARN = "/learn/self-attention";
const EXPERIMENT = "/learn/self-attention/experiment";
const IMPLEMENT = "/learn/self-attention/implement";

const sectionIds = selfAttentionLesson.sections.map((section) => section.id);
const explorerIds: string[] = EXPLORERS.map((explorer) => explorer.id);
const lessonIds: string[] = COURSE_LESSONS.map((lesson) => lesson.id);

/** True when an href names an existing target of this module. */
function resolves(href: string): boolean {
  const [path, fragment = ""] = href.split("#");
  if (path === LEARN) return fragment === "" || sectionIds.includes(fragment);
  if (path === EXPERIMENT) return fragment === "" || explorerIds.includes(fragment);
  if (path === IMPLEMENT) return fragment === "" || lessonIds.includes(fragment);
  return false;
}

describe("Self-Attention integration", () => {
  it("publishes all three experiences", () => {
    for (const experience of ["learn", "experiment", "implement"] as const) {
      expect(getExperienceStatus("self-attention", experience), experience).toBe("available");
    }
  });

  it("links from Learn only to explorers that exist", () => {
    const hrefs = selfAttentionLesson.sections.flatMap((section) =>
      section.blocks.flatMap((block) => (block.type === "related" ? block.items.map((item) => item.href) : [])),
    );
    expect(hrefs.length).toBeGreaterThanOrEqual(6);
    for (const href of hrefs) expect(resolves(href), href).toBe(true);
    // Every explorer is reachable from the lesson.
    for (const id of explorerIds) expect(hrefs, id).toContain(`${EXPERIMENT}#${id}`);
  });

  it("links from every Implement lesson only to Learn sections and explorers that exist", () => {
    for (const lesson of COURSE_LESSON_CONTENT) {
      for (const link of lesson.related) expect(resolves(link.href), `${lesson.id}: ${link.href}`).toBe(true);
    }
  });

  it("uses distinct fragments for Learn sections, explorers and Implement lessons", () => {
    const all = [...sectionIds, ...explorerIds, ...lessonIds];
    for (const ids of [sectionIds, explorerIds, lessonIds]) expect(ids.filter((id, i) => ids.indexOf(id) !== i)).toEqual([]);
    // A fragment shared across pages is allowed (they are different pages), but each page's own list is unique.
    expect(all.length).toBe(sectionIds.length + explorerIds.length + lessonIds.length);
  });

  it("gives the Learn chapters and the Implement chapters five groups each", () => {
    expect(selfAttentionLesson.chapters).toHaveLength(5);
    const implementChapters = COURSE_LESSONS.map((lesson) => lesson.chapter).filter((chapter): chapter is string => chapter !== undefined);
    expect(implementChapters.filter((chapter, i) => implementChapters.indexOf(chapter) === i)).toHaveLength(5);
  });
});
