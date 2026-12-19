/**
 * Optional chapters were added to the shared table of contents and the shared Implement navigator.
 * Lessons and courses without chapters (Tokenization, Embeddings, Positional Encoding) must render
 * exactly as before: the baseline HTML was rendered from origin/main with the same inputs.
 */
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { CourseNavigator } from "../../implement/shared/CourseNavigator";
import baseline from "./chapterless-baseline.json";
import { TocLinks } from "./toc-links";

const TOC_ITEMS = [
  { id: "introduction", label: "Introduction" },
  { id: "a", label: "Alpha", number: "01" },
  { id: "b", label: "Beta", number: "02" },
];
const LESSONS = [
  { id: "intro", number: 0, title: "Intro", summary: "S0", body: "B0" },
  { id: "one", number: 1, title: "One", summary: "S1", body: "B1" },
];

describe("shared components without chapters", () => {
  it("render the table of contents exactly as on main", () => {
    expect(renderToStaticMarkup(createElement(TocLinks, { items: TOC_ITEMS, activeId: "a" }))).toBe(baseline.toc);
  });

  it("render the Implement navigator exactly as on main", () => {
    expect(renderToStaticMarkup(createElement(CourseNavigator, { lessons: LESSONS }))).toBe(baseline.nav);
  });
});

describe("shared components with chapters", () => {
  it("group table-of-contents items under their chapter", () => {
    const html = renderToStaticMarkup(
      createElement(TocLinks, { items: [TOC_ITEMS[0] ?? { id: "x", label: "x" }, { id: "a", label: "Alpha", number: "01", chapter: "Chapter 1 · One" }, { id: "b", label: "Beta", number: "02", chapter: "Chapter 1 · One" }] }),
    );
    expect(html.match(/Chapter 1 · One/g)).toHaveLength(1);
    expect(html).toContain('href="#a"');
    expect(html).toContain('href="#b"');
  });

  it("group navigator lessons in the sidebar and in optgroups", () => {
    const html = renderToStaticMarkup(
      createElement(CourseNavigator, { lessons: [LESSONS[0] ?? { id: "x", number: 0, title: "x", summary: "", body: "" }, { ...(LESSONS[1] ?? { id: "y", number: 1, title: "y", summary: "", body: "" }), chapter: "1 · Basics" }] }),
    );
    expect(html).toContain('<optgroup label="1 · Basics">');
    expect(html).toContain(">1 · Basics</p>");
  });
});
