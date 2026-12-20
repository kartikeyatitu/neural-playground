import { CourseNavigator } from "@/components/implement/shared/CourseNavigator";
import { CourseProgressProvider } from "@/components/implement/shared/CourseProgress";
import { Callout } from "@/components/learn/lesson/Callout";
import { MULTI_HEAD_LESSON_CONTENT } from "@/content/implement/multi-head-attention/course-lessons";
import { MULTI_HEAD_LESSONS, type MultiHeadLessonId } from "@/content/implement/multi-head-attention/lessons";
import { CourseIntroduction } from "./CourseIntroduction";
import { MultiHeadLesson } from "./MultiHeadLesson";

/** Lessons in the course (everything except the introduction). */
const TOTAL = MULTI_HEAD_LESSONS.length - 1;

function bodyFor(id: MultiHeadLessonId) {
  if (id === "how-this-lab-works") return <CourseIntroduction />;
  const content = MULTI_HEAD_LESSON_CONTENT.find((lesson) => lesson.id === id);
  const index = MULTI_HEAD_LESSONS.findIndex((lesson) => lesson.id === id);
  const chapter = MULTI_HEAD_LESSONS[index]?.chapter;
  return content ? <MultiHeadLesson lesson={content} number={index} total={TOTAL} {...(chapter ? { chapter } : {})} /> : null;
}

/**
 * The Multi-Head Attention Implement experience. A Server Component: lessons render here and are
 * handed to the shared client navigator, grouped by chapter; progress is kept for this visit only.
 */
export function MultiHeadImplementLab() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Multi-Head Attention Implementation Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Implement multi-head attention in TypeScript: configuration and validation, splitting packed tensors, per-head and packed projections, attention in every
          head, shared masks, positions, concatenation, the output projection, the complete layer, and its cost and edge cases.
        </p>
      </header>

      <Callout
        tone="note"
        title="How the code runs"
        text="Lessons show the exact source of the TypeScript functions in lib/attention, compiled into this app. `Run` executes them on the matrices you type, `Run tests` executes fixed test cases, and the code traces replay real calls step by step; Vitest runs the same cases. The weights are small hand-made values, not trained parameters. Nothing is evaluated from text, so there is no `eval`."
      />

      <CourseProgressProvider>
        <CourseNavigator
          lessons={MULTI_HEAD_LESSONS.map((lesson, index) => ({
            id: lesson.id,
            number: index,
            title: lesson.title,
            summary: lesson.summary,
            ...(lesson.chapter ? { chapter: lesson.chapter } : {}),
            body: bodyFor(lesson.id),
          }))}
        />
      </CourseProgressProvider>
    </div>
  );
}
