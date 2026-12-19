"use client";

import { useEffect, useRef, useSyncExternalStore, type ReactNode } from "react";
import { useCourseProgress } from "./CourseProgress";

export interface CourseLesson {
  id: string;
  number: number;
  title: string;
  summary: string;
  /** Optional chapter title; consecutive lessons with the same chapter are listed under it. */
  chapter?: string;
  /** The lesson, rendered on the server. */
  body: ReactNode;
}

/** Consecutive lessons grouped by chapter; a lesson without a chapter is a group of its own. */
function groupByChapter(lessons: readonly CourseLesson[]): { chapter: string | undefined; lessons: CourseLesson[] }[] {
  const groups: { chapter: string | undefined; lessons: CourseLesson[] }[] = [];
  for (const lesson of lessons) {
    const last = groups[groups.length - 1];
    if (last && lesson.chapter !== undefined && last.chapter === lesson.chapter) last.lessons.push(lesson);
    else groups.push({ chapter: lesson.chapter, lessons: [lesson] });
  }
  return groups;
}

// The selected lesson lives in the URL hash (#bpe-training), so lessons can be linked and
// the back button works. No element has the lesson ID as its id, so the page never jumps.
const subscribe = (onChange: () => void) => {
  window.addEventListener("hashchange", onChange);
  return () => window.removeEventListener("hashchange", onChange);
};
const readHash = () => decodeURIComponent(window.location.hash.slice(1));
const serverHash = () => "";

const pad = (n: number) => String(n).padStart(2, "0");

/** Lesson list (sidebar on large screens, a select on small ones) and the selected lesson. */
export function CourseNavigator({ lessons }: { lessons: readonly CourseLesson[] }) {
  const hash = useSyncExternalStore(subscribe, readHash, serverHash);
  const index = Math.max(0, lessons.findIndex((lesson) => lesson.id === hash));
  const current = lessons[index];
  const previous = lessons[index - 1];
  const next = lessons[index + 1];
  const progress = useCourseProgress();
  const done = (id: string) => progress?.isComplete(id) ?? false;
  const headingRef = useRef<HTMLHeadingElement>(null);
  const firstRender = useRef(true);

  // After switching lessons, move focus to the new lesson's heading and bring it into view.
  useEffect(() => {
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    headingRef.current?.focus({ preventScroll: true });
    headingRef.current?.scrollIntoView({ block: "start" });
  }, [index]);

  if (!current) return null;
  const hasChapters = lessons.some((lesson) => lesson.chapter !== undefined);
  const option = (lesson: CourseLesson) => (
    <option key={lesson.id} value={lesson.id}>
      {pad(lesson.number)} · {lesson.title}
      {done(lesson.id) ? " ✓" : ""}
    </option>
  );
  const item = (lesson: CourseLesson) => {
    const selected = lesson.id === current.id;
    return (
      <li key={lesson.id}>
        <a
          href={`#${lesson.id}`}
          aria-current={selected ? "step" : undefined}
          className={`flex gap-2.5 rounded-lg px-2.5 py-2 focus-visible:outline-2 focus-visible:outline-accent ${
            selected ? "bg-accent/10 text-fg" : "text-muted hover:bg-surface hover:text-fg"
          }`}
        >
          <span className={`font-mono text-xs leading-5 ${selected ? "text-blue-300" : ""}`}>{pad(lesson.number)}</span>
          <span className="flex flex-col">
            <span className="text-sm leading-5 font-medium">
              {lesson.title}
              {done(lesson.id) && (
                <span className="ml-1.5 text-emerald-300">
                  ✓<span className="sr-only"> (completed)</span>
                </span>
              )}
            </span>
            <span className="text-xs leading-5 text-muted">{lesson.summary}</span>
          </span>
        </a>
      </li>
    );
  };

  return (
    <div className="grid gap-6 lg:grid-cols-[16rem_minmax(0,1fr)] lg:items-start">
      <nav aria-label="Implementation lessons" className="lg:sticky lg:top-20">
        <label className="flex flex-col gap-1.5 lg:hidden">
          <span className="text-sm font-medium text-fg">Lesson</span>
          <select
            value={current.id}
            onChange={(event) => {
              window.location.hash = event.target.value;
            }}
            className="rounded-lg border border-line bg-canvas px-3 py-2 text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent"
          >
            {hasChapters
              ? groupByChapter(lessons).map((group) =>
                  group.chapter === undefined ? (
                    group.lessons.map(option)
                  ) : (
                    <optgroup key={group.chapter} label={group.chapter}>
                      {group.lessons.map(option)}
                    </optgroup>
                  ),
                )
              : lessons.map(option)}
          </select>
        </label>
        <ol className="hidden max-h-[calc(100vh-7rem)] flex-col gap-0.5 overflow-y-auto pr-1 lg:flex">
          {hasChapters
            ? groupByChapter(lessons).map((group) =>
                group.chapter === undefined ? (
                  group.lessons.map(item)
                ) : (
                  <li key={group.chapter} className="flex flex-col gap-0.5 pt-3">
                    <p className="px-2.5 pb-1 text-xs font-medium tracking-wide text-fg">{group.chapter}</p>
                    <ol className="flex flex-col gap-0.5">{group.lessons.map(item)}</ol>
                  </li>
                ),
              )
            : lessons.map(item)}
        </ol>
      </nav>

      <div className="flex min-w-0 flex-col gap-6 rounded-2xl bg-surface p-5 sm:p-6">
        <h3 ref={headingRef} tabIndex={-1} className="scroll-mt-24 text-xl font-semibold tracking-tight text-fg focus:outline-none sm:text-2xl">
          {current.title}
        </h3>
        {lessons.map((lesson) => (
          <div key={lesson.id} hidden={lesson.id !== current.id}>
            {lesson.body}
          </div>
        ))}
        <nav aria-label="Previous and next lesson" className="grid gap-3 border-t border-line pt-5 sm:grid-cols-2">
          {previous ? (
            <a href={`#${previous.id}`} className="flex flex-col rounded-xl border border-line px-4 py-3 hover:border-accent focus-visible:outline-2 focus-visible:outline-accent">
              <span className="text-xs text-muted">← Previous</span>
              <span className="text-sm font-medium text-fg">{previous.title}</span>
            </a>
          ) : (
            <span />
          )}
          {next && (
            <a href={`#${next.id}`} className="flex flex-col rounded-xl border border-line px-4 py-3 text-right hover:border-accent focus-visible:outline-2 focus-visible:outline-accent sm:col-start-2">
              <span className="text-xs text-muted">Next →</span>
              <span className="text-sm font-medium text-fg">{next.title}</span>
            </a>
          )}
        </nav>
      </div>
    </div>
  );
}
