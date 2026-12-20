import Link from "next/link";
import { MathText } from "@/components/multi-head/ui";
import { MULTI_HEAD_INTRODUCTION, MULTI_HEAD_LESSONS } from "@/content/implement/multi-head-attention/lessons";
import { moduleHref } from "@/content/module-registry";
import { LayerDiagram } from "./LayerDiagram";

/**
 * The first entry in the navigator: what the course builds, the architecture it implements, how
 * each lesson works, the programming concepts, the complexity conventions, what is simplified and
 * the outline by chapter. A Server Component.
 */
export function CourseIntroduction() {
  const lessons = MULTI_HEAD_LESSONS.filter((lesson) => lesson.id !== "how-this-lab-works");
  const chapters = lessons.map((lesson) => lesson.chapter ?? "").filter((chapter, i, all) => all.indexOf(chapter) === i);
  const heading = "text-base font-semibold text-fg";

  return (
    <article className="flex min-w-0 flex-col gap-8">
      <section aria-labelledby="mh-problem-heading" className="flex flex-col gap-3">
        <h4 id="mh-problem-heading" className={heading}>
          What you will build
        </h4>
        {MULTI_HEAD_INTRODUCTION.problem.map((paragraph) => (
          <p key={paragraph} className="text-base leading-7 text-muted">
            <MathText text={paragraph} />
          </p>
        ))}
        <ul className="flex list-disc flex-col gap-1.5 pl-5 text-sm leading-6 text-muted marker:text-line">
          {MULTI_HEAD_INTRODUCTION.build.map((item) => (
            <li key={item}>
              <MathText text={item} />
            </li>
          ))}
        </ul>
        <p className="text-sm leading-6 text-muted">
          New to the idea? Start with the{" "}
          <Link href={moduleHref("multi-head-attention")} className="rounded text-blue-300 underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-accent">
            Multi-Head Attention Learn lesson
          </Link>
          ; the single-head functions are built in the{" "}
          <Link href={moduleHref("self-attention", "implement")} className="rounded text-blue-300 underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-accent">
            Self-Attention course
          </Link>
          .
        </p>
      </section>

      <section aria-labelledby="mh-architecture-heading" className="flex flex-col gap-3">
        <h4 id="mh-architecture-heading" className={heading}>
          The architecture you will implement
        </h4>
        <LayerDiagram caption="multiHeadAttention, stage by stage, with the function that implements each stage" highlight={["config", "positions", "project", "split", "rope", "mask", "attention", "concat", "output"]} />
      </section>

      <section aria-labelledby="mh-steps-heading" className="flex flex-col gap-3">
        <h4 id="mh-steps-heading" className={heading}>
          How each lesson works
        </h4>
        <ol className="grid gap-3 sm:grid-cols-2">
          {MULTI_HEAD_INTRODUCTION.steps.map((step, index) => (
            <li key={step.title} className="flex flex-col gap-1.5 rounded-xl border border-line bg-canvas/40 p-4">
              <span className="text-sm font-medium text-fg">
                <span className="mr-2 font-mono text-xs text-blue-300">{index + 1}</span>
                {step.title}
              </span>
              <span className="text-sm leading-6 text-muted">{step.text}</span>
            </li>
          ))}
        </ol>
        <p className="rounded-xl border border-amber-300/40 bg-amber-300/5 px-4 py-3 text-sm leading-6 text-muted">
          <span className="font-medium text-fg">What you cannot do here: </span>
          type your own code and run it. Nothing on these pages evaluates text as code. You change inputs, and the page runs the compiled functions shown in each
          lesson; exercises let you choose between real implementations. To experiment freely, copy the code into your own project.
        </p>
      </section>

      <section aria-labelledby="mh-concepts-heading" className="flex flex-col gap-3">
        <h4 id="mh-concepts-heading" className={heading}>
          JavaScript and TypeScript in this course, and why
        </h4>
        <dl className="grid gap-3 sm:grid-cols-2">
          {MULTI_HEAD_INTRODUCTION.concepts.map((concept) => (
            <div key={concept.name} className="flex flex-col gap-1 rounded-xl border border-line bg-canvas/40 p-3">
              <dt className="text-sm font-medium text-fg">{concept.name}</dt>
              <dd className="text-sm leading-6 text-muted">
                <MathText text={concept.why} />
              </dd>
            </div>
          ))}
        </dl>
      </section>

      <section aria-labelledby="mh-complexity-heading" className="flex flex-col gap-3">
        <h4 id="mh-complexity-heading" className={heading}>
          How complexity is stated
        </h4>
        <ul className="flex list-disc flex-col gap-1.5 pl-5 text-sm leading-6 text-muted marker:text-line">
          {MULTI_HEAD_INTRODUCTION.complexity.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="mh-simplified-heading" className="flex flex-col gap-3">
        <h4 id="mh-simplified-heading" className={heading}>
          What is simplified
        </h4>
        <ul className="flex list-disc flex-col gap-1.5 pl-5 text-sm leading-6 text-muted marker:text-line">
          {MULTI_HEAD_INTRODUCTION.simplified.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="mh-plan-heading" className="flex flex-col gap-4">
        <h4 id="mh-plan-heading" className={heading}>
          Course outline
        </h4>
        {chapters.map((chapter) => (
          <div key={chapter} className="flex flex-col gap-2">
            <p className="text-sm font-medium text-fg">Chapter {chapter}</p>
            <ol className="flex flex-col gap-2">
              {lessons
                .filter((lesson) => (lesson.chapter ?? "") === chapter)
                .map((lesson) => (
                  <li key={lesson.id}>
                    <a href={`#${lesson.id}`} className="flex items-start gap-3 rounded-lg border border-line px-3 py-2 hover:border-accent focus-visible:outline-2 focus-visible:outline-accent">
                      <span className="font-mono text-xs leading-5 text-blue-300">{String(lessons.indexOf(lesson) + 1).padStart(2, "0")}</span>
                      <span className="flex flex-col">
                        <span className="text-sm font-medium text-fg">{lesson.title}</span>
                        <span className="text-xs text-muted">
                          <MathText text={lesson.summary} />
                        </span>
                      </span>
                    </a>
                  </li>
                ))}
            </ol>
          </div>
        ))}
      </section>
    </article>
  );
}
