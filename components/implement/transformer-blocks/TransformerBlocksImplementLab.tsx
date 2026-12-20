import { CourseNavigator } from "@/components/implement/shared/CourseNavigator";
import { CourseProgressProvider } from "@/components/implement/shared/CourseProgress";
import { FunctionPipeline } from "@/components/implement/shared/FunctionPipeline";
import { TracedCourseIntroduction } from "@/components/implement/shared/TracedCourseIntroduction";
import { TracedLesson } from "@/components/implement/shared/TracedLesson";
import { Callout } from "@/components/learn/lesson/Callout";
import { CODE_SNIPPETS } from "@/content/implement/transformer-blocks/code-snippets.generated";
import { TB_LESSON_CONTENT } from "@/content/implement/transformer-blocks/course-lessons";
import { TB_INTRODUCTION, TB_LESSONS, TB_PIPELINE, type TbLessonId } from "@/content/implement/transformer-blocks/lessons";
import { TB_EXERCISES } from "@/lib/transformer-course/registry";
import { TbExercise, TbRunner, TbTests } from "./Islands";

const TOTAL = TB_LESSONS.length - 1;

function bodyFor(id: TbLessonId) {
  if (id === "how-this-lab-works") {
    return <TracedCourseIntroduction intro={TB_INTRODUCTION} lessons={TB_LESSONS} learn={{ href: "/learn/transformer-blocks", title: "Transformer Blocks" }} diagram={<FunctionPipeline caption="From a linear layer to a stack of blocks" stages={TB_PIPELINE} highlight={TB_PIPELINE.map((s) => s.id)} />} />;
  }
  const lesson = TB_LESSON_CONTENT.find((l) => l.id === id);
  if (!lesson) return null;
  const index = TB_LESSONS.findIndex((l) => l.id === id);
  const chapter = TB_LESSONS[index]?.chapter;
  const sources = TB_EXERCISES[lesson.id].candidates.map((c) => ({ id: c.id, file: CODE_SNIPPETS[c.snippet]?.file ?? "", code: CODE_SNIPPETS[c.snippet]?.code ?? "" }));
  return (
    <TracedLesson
      lesson={lesson}
      number={index}
      total={TOTAL}
      {...(chapter ? { chapter } : {})}
      snippets={CODE_SNIPPETS}
      diagram={<FunctionPipeline caption={lesson.diagram.caption} stages={TB_PIPELINE} highlight={lesson.diagram.highlight} />}
      exercise={<TbExercise lessonId={lesson.id} sources={sources} />}
      runner={<TbRunner lessonId={lesson.id} />}
      tests={<TbTests lessonId={lesson.id} />}
    />
  );
}

/** The Transformer Blocks Implement experience (a Server Component; lessons are client-navigated). */
export function TransformerBlocksImplementLab() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Transformer Blocks Implementation Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Implement linear layers, ReLU, exact GELU and SiLU, feed-forward networks and SwiGLU, residual connections, LayerNorm and RMSNorm, Pre-LN and Post-LN blocks, stacks, and their costs.
        </p>
      </header>
      <Callout
        tone="note"
        title="How the code runs"
        text="Lessons show the exact source of lib/transformer, compiled into this app; `Run`, `Run tests` and the code traces execute it on fixed or typed inputs. Weights are hand-made, not trained. Nothing is evaluated from text."
      />
      <CourseProgressProvider>
        <CourseNavigator lessons={TB_LESSONS.map((l, i) => ({ id: l.id, number: i, title: l.title, summary: l.summary, ...(l.chapter ? { chapter: l.chapter } : {}), body: bodyFor(l.id) }))} />
      </CourseProgressProvider>
    </div>
  );
}
