import { CourseNavigator } from "@/components/implement/shared/CourseNavigator";
import { CourseProgressProvider } from "@/components/implement/shared/CourseProgress";
import { Callout } from "@/components/learn/lesson/Callout";
import { COURSE_LESSON_CONTENT } from "@/content/implement/positional-encoding/course-lessons";
import { COURSE_LESSONS, type PositionalLessonId } from "@/content/implement/positional-encoding/lessons";
import { CourseIntroduction } from "./CourseIntroduction";
import { PositionalLesson } from "./PositionalLesson";

/** Lessons whose content exists, in course order; the navigator lists only these and the introduction. */
const BUILT: readonly PositionalLessonId[] = COURSE_LESSON_CONTENT.map((lesson) => lesson.id);
const AVAILABLE = COURSE_LESSONS.filter((lesson) => lesson.id === "how-this-lab-works" || BUILT.includes(lesson.id));
/** Lessons in the full course (everything except the introduction). */
const TOTAL = COURSE_LESSONS.length - 1;

function bodyFor(id: PositionalLessonId) {
  if (id === "how-this-lab-works") return <CourseIntroduction built={BUILT} />;
  const content = COURSE_LESSON_CONTENT.find((lesson) => lesson.id === id);
  const number = COURSE_LESSONS.findIndex((lesson) => lesson.id === id);
  return content ? <PositionalLesson lesson={content} number={number} total={TOTAL} /> : null;
}

/**
 * The Positional Encoding Implement experience. A Server Component: lessons render here and are
 * handed to the shared client navigator; progress is kept for this visit only.
 */
export function PositionalImplementLab() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Positional Encoding Implementation Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Implement positional encoding in TypeScript: position vectors, sinusoidal encodings and their matrix, adding position to
          token embeddings, learned position tables, and rotary position embeddings for queries and keys.
        </p>
      </header>

      <Callout
        tone="note"
        title="How the code runs"
        text="Lessons show the exact source of real TypeScript modules compiled into this app. `Run` executes them on the inputs you type and `Run tests` executes fixed test cases; Vitest runs the same cases. Token embeddings and other example vectors are small hand-made values, not parameters of a trained model. Nothing is evaluated from text, so there is no `eval`."
      />

      <CourseProgressProvider>
        <CourseNavigator
          lessons={AVAILABLE.map((lesson) => ({
            id: lesson.id,
            number: COURSE_LESSONS.indexOf(lesson),
            title: lesson.title,
            summary: lesson.summary,
            body: bodyFor(lesson.id),
          }))}
        />
      </CourseProgressProvider>
    </div>
  );
}
