import { CourseNavigator } from "@/components/implement/shared/CourseNavigator";
import { CourseProgressProvider } from "@/components/implement/shared/CourseProgress";
import { FunctionPipeline } from "@/components/implement/shared/FunctionPipeline";
import { TracedCourseIntroduction } from "@/components/implement/shared/TracedCourseIntroduction";
import { TracedLesson } from "@/components/implement/shared/TracedLesson";
import { Callout } from "@/components/learn/lesson/Callout";
import { CODE_SNIPPETS } from "@/content/implement/transformer-architectures/code-snippets.generated";
import { TA_LESSON_CONTENT } from "@/content/implement/transformer-architectures/course-lessons";
import { TA_INTRODUCTION, TA_LESSONS, TA_PIPELINE, type TaLessonId } from "@/content/implement/transformer-architectures/lessons";
import { TA_EXERCISES } from "@/lib/architectures-course/registry";
import { TaExercise, TaRunner, TaTests } from "./Islands";

const TOTAL = TA_LESSONS.length - 1;

function bodyFor(id: TaLessonId) {
  if (id === "how-this-lab-works") {
    return <TracedCourseIntroduction intro={TA_INTRODUCTION} lessons={TA_LESSONS} learn={{ href: "/learn/transformer-architectures", title: "Transformer Architectures" }} diagram={<FunctionPipeline caption="From token ids to three model families" stages={TA_PIPELINE} highlight={TA_PIPELINE.map((s) => s.id)} />} />;
  }
  const lesson = TA_LESSON_CONTENT.find((l) => l.id === id);
  if (!lesson) return null;
  const index = TA_LESSONS.findIndex((l) => l.id === id);
  const chapter = TA_LESSONS[index]?.chapter;
  const sources = TA_EXERCISES[lesson.id].candidates.map((c) => ({ id: c.id, file: CODE_SNIPPETS[c.snippet]?.file ?? "", code: CODE_SNIPPETS[c.snippet]?.code ?? "" }));
  return (
    <TracedLesson
      lesson={lesson}
      number={index}
      total={TOTAL}
      {...(chapter ? { chapter } : {})}
      snippets={CODE_SNIPPETS}
      diagram={<FunctionPipeline caption={lesson.diagram.caption} stages={TA_PIPELINE} highlight={lesson.diagram.highlight} />}
      exercise={<TaExercise lessonId={lesson.id} sources={sources} />}
      runner={<TaRunner lessonId={lesson.id} />}
      tests={<TaTests lessonId={lesson.id} />}
    />
  );
}

/** The Transformer Architectures Implement experience (a Server Component; lessons are client-navigated). */
export function ArchitecturesImplementLab() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Transformer Architectures Implementation Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Implement configuration checks, encoder, causal and cross-attention masks, cross-attention, encoder-only, decoder-only and encoder-decoder forward passes, vocabulary heads and parameter counts.
        </p>
      </header>
      <Callout
        tone="note"
        title="How the code runs"
        text="Lessons show the exact source of lib/architectures, compiled into this app; `Run`, `Run tests` and the code traces execute it on fixed or typed inputs. Weights are synthetic (seeded), never trained, so predictions are meaningless; shapes and dependencies are exact. Nothing is evaluated from text."
      />
      <CourseProgressProvider>
        <CourseNavigator lessons={TA_LESSONS.map((l, i) => ({ id: l.id, number: i, title: l.title, summary: l.summary, ...(l.chapter ? { chapter: l.chapter } : {}), body: bodyFor(l.id) }))} />
      </CourseProgressProvider>
    </div>
  );
}
