import { CourseNavigator } from "@/components/implement/shared/CourseNavigator";
import { CourseProgressProvider } from "@/components/implement/shared/CourseProgress";
import { Callout } from "@/components/learn/lesson/Callout";
import { COURSE_LESSON_CONTENT } from "@/content/implement/self-attention/course-lessons";
import { COURSE_LESSONS, type SelfAttentionLessonId } from "@/content/implement/self-attention/lessons";
import { CourseIntroduction } from "./CourseIntroduction";
import { SelfAttentionLesson } from "./SelfAttentionLesson";

/** Lessons in the course (everything except the introduction). */
const TOTAL = COURSE_LESSONS.length - 1;

function bodyFor(id: SelfAttentionLessonId) {
  if (id === "how-this-lab-works") return <CourseIntroduction />;
  const content = COURSE_LESSON_CONTENT.find((lesson) => lesson.id === id);
  const index = COURSE_LESSONS.findIndex((lesson) => lesson.id === id);
  const chapter = COURSE_LESSONS[index]?.chapter;
  return content ? <SelfAttentionLesson lesson={content} number={index} total={TOTAL} {...(chapter ? { chapter } : {})} /> : null;
}

/**
 * The Self-Attention Implement experience. A Server Component: lessons render here and are handed
 * to the shared client navigator, grouped by chapter; progress is kept for this visit only.
 */
export function SelfAttentionImplementLab() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Self-Attention Implementation Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Implement single-head attention in TypeScript, from transpose and matrix multiplication to queries, keys and values, a stable softmax,
          causal and padding masks, scaled dot-product attention, self-attention and positional information.
        </p>
      </header>

      <Callout
        tone="note"
        title="How the code runs"
        text="Lessons show the exact source of the TypeScript functions in lib/attention, compiled into this app. `Run` executes them on the matrices you type and `Run tests` executes fixed test cases; Vitest runs the same cases. X and the weight matrices are small hand-made values, not trained parameters. Nothing is evaluated from text, so there is no `eval`."
      />

      <CourseProgressProvider>
        <CourseNavigator
          lessons={COURSE_LESSONS.map((lesson, index) => ({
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
