import { CourseNavigator } from "@/components/implement/shared/CourseNavigator";
import { CourseProgressProvider } from "@/components/implement/shared/CourseProgress";
import { Callout } from "@/components/learn/lesson/Callout";
import { COURSE_LESSONS } from "@/content/implement/embeddings/lessons";
import { CourseIntroduction } from "./CourseIntroduction";
import { VectorsLesson } from "./VectorsLesson";

/** Lessons with content today. */
const BUILT_LESSONS = COURSE_LESSONS.filter((lesson) => lesson.id !== "how-this-lab-works").length;

/**
 * The Embeddings Implement experience. A Server Component: lessons render here and are handed
 * to the shared client navigator; progress is kept for this visit only.
 */
export function EmbeddingsImplementLab() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Embeddings Implementation Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Build the maths behind embeddings in TypeScript: vectors first, then the embedding table, lookup, similarity and
          training.
        </p>
      </header>

      <Callout
        tone="note"
        title="How the code runs"
        text="Lessons show the exact source of real TypeScript modules compiled into this app. `Run` executes them on the inputs you type and `Run tests` executes fixed test cases; Vitest runs the same cases. You change inputs and choose lines in exercises, but never type code that runs: nothing is evaluated from text, so there is no `eval`."
      />

      <CourseProgressProvider>
        <CourseNavigator
          lessons={COURSE_LESSONS.map((lesson, index) => ({
            id: lesson.id,
            number: index,
            title: lesson.title,
            summary: lesson.summary,
            body: lesson.id === "vectors" ? <VectorsLesson number={index} total={BUILT_LESSONS} /> : <CourseIntroduction />,
          }))}
        />
      </CourseProgressProvider>
    </div>
  );
}
