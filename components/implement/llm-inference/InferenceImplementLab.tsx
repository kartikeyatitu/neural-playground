import { CourseNavigator } from "@/components/implement/shared/CourseNavigator";
import { CourseProgressProvider } from "@/components/implement/shared/CourseProgress";
import { FunctionPipeline } from "@/components/implement/shared/FunctionPipeline";
import { TracedCourseIntroduction } from "@/components/implement/shared/TracedCourseIntroduction";
import { TracedLesson } from "@/components/implement/shared/TracedLesson";
import { Callout } from "@/components/learn/lesson/Callout";
import { CODE_SNIPPETS } from "@/content/implement/llm-inference/code-snippets.generated";
import { LI_LESSON_CONTENT } from "@/content/implement/llm-inference/course-lessons";
import { LI_INTRODUCTION, LI_LESSONS, LI_PIPELINE, type LiLessonId } from "@/content/implement/llm-inference/lessons";
import { LI_EXERCISES } from "@/lib/inference-course/registry";
import { LiExercise, LiRunner, LiTests } from "./Islands";

const TOTAL = LI_LESSONS.length - 1;

function bodyFor(id: LiLessonId) {
  if (id === "how-this-lab-works") {
    return <TracedCourseIntroduction intro={LI_INTRODUCTION} lessons={LI_LESSONS} learn={{ href: "/learn/llm-inference", title: "LLM Inference" }} diagram={<FunctionPipeline caption="From logits to generated text" stages={LI_PIPELINE} highlight={LI_PIPELINE.map((s) => s.id)} />} />;
  }
  const lesson = LI_LESSON_CONTENT.find((l) => l.id === id);
  if (!lesson) return null;
  const index = LI_LESSONS.findIndex((l) => l.id === id);
  const chapter = LI_LESSONS[index]?.chapter;
  const sources = LI_EXERCISES[lesson.id].candidates.map((c) => ({ id: c.id, file: CODE_SNIPPETS[c.snippet]?.file ?? "", code: CODE_SNIPPETS[c.snippet]?.code ?? "" }));
  return (
    <TracedLesson
      lesson={lesson}
      number={index}
      total={TOTAL}
      {...(chapter ? { chapter } : {})}
      snippets={CODE_SNIPPETS}
      diagram={<FunctionPipeline caption={lesson.diagram.caption} stages={LI_PIPELINE} highlight={lesson.diagram.highlight} />}
      exercise={<LiExercise lessonId={lesson.id} sources={sources} />}
      runner={<LiRunner lessonId={lesson.id} />}
      tests={<LiTests lessonId={lesson.id} />}
    />
  );
}

/** The LLM Inference Implement experience (a Server Component; lessons are client-navigated). */
export function InferenceImplementLab() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">LLM Inference Implementation Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Implement stable softmax, greedy decoding, temperature, top-k and top-p filtering, seeded sampling, the repetition penalty, the generation loop, a KV cache with cached decoding steps, and cost and latency estimates.
        </p>
      </header>
      <Callout
        tone="note"
        title="How the code runs"
        text="Lessons show the exact source of lib/inference, compiled into this app; `Run`, `Run tests` and the code traces execute it on fixed or typed inputs. The model is Module 07's decoder-only stack with synthetic (seeded) weights, so generated words are meaningless; the decoding mechanics are exact. Nothing is evaluated from text."
      />
      <CourseProgressProvider>
        <CourseNavigator lessons={LI_LESSONS.map((l, i) => ({ id: l.id, number: i, title: l.title, summary: l.summary, ...(l.chapter ? { chapter: l.chapter } : {}), body: bodyFor(l.id) }))} />
      </CourseProgressProvider>
    </div>
  );
}
