import Link from "next/link";
import { RichText } from "@/components/learn/lesson/RichText";
import { COURSE_LESSONS, INTRODUCTION, type PositionalLessonId } from "@/content/implement/positional-encoding/lessons";
import { moduleHref } from "@/content/module-registry";

/**
 * The first entry in the navigator: what positional encoding solves, what the course builds,
 * how to use each lesson, and what is simplified. A Server Component.
 */
export function CourseIntroduction({ built }: { built: readonly PositionalLessonId[] }) {
  const lessons = COURSE_LESSONS.filter((lesson) => lesson.id !== "how-this-lab-works");
  const first = lessons.find((lesson) => built.includes(lesson.id));

  return (
    <article className="flex min-w-0 flex-col gap-8">
      <section aria-labelledby="pe-problem-heading" className="flex flex-col gap-3">
        <h4 id="pe-problem-heading" className="text-base font-semibold text-fg">
          The problem positional encoding solves
        </h4>
        {INTRODUCTION.problem.map((paragraph) => (
          <p key={paragraph} className="text-base leading-7 text-muted">
            <RichText text={paragraph} />
          </p>
        ))}
        <p className="text-sm leading-6 text-muted">
          New to the idea? Start with the{" "}
          <Link href={moduleHref("positional-encoding")} className="rounded text-blue-300 underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-accent">
            Positional Encoding Learn lesson
          </Link>
          .
        </p>
      </section>

      <section aria-labelledby="pe-build-heading" className="flex flex-col gap-3">
        <h4 id="pe-build-heading" className="text-base font-semibold text-fg">
          What you will implement
        </h4>
        <ul className="flex list-disc flex-col gap-1.5 pl-5 text-sm leading-6 text-muted marker:text-line">
          {INTRODUCTION.build.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="pe-steps-heading" className="flex flex-col gap-3">
        <h4 id="pe-steps-heading" className="text-base font-semibold text-fg">
          How each lesson works
        </h4>
        <ol className="grid gap-3 sm:grid-cols-2">
          {INTRODUCTION.steps.map((step, index) => (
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
          type your own code and run it. Nothing on these pages evaluates text as code. You change inputs, and the page runs the
          compiled functions shown in each lesson; exercises let you choose between real implementations. To experiment freely, copy
          the code into your own project.
        </p>
      </section>

      <section aria-labelledby="pe-simplified-heading" className="flex flex-col gap-3">
        <h4 id="pe-simplified-heading" className="text-base font-semibold text-fg">
          What is simplified
        </h4>
        <ul className="flex list-disc flex-col gap-1.5 pl-5 text-sm leading-6 text-muted marker:text-line">
          {INTRODUCTION.simplified.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="pe-plan-heading" className="flex flex-col gap-3">
        <h4 id="pe-plan-heading" className="text-base font-semibold text-fg">
          Course outline
        </h4>
        <ol className="flex flex-col gap-2">
          {lessons.map((lesson, index) => {
            const ready = built.includes(lesson.id);
            const inner = (
              <>
                <span className="font-mono text-xs leading-5 text-blue-300">{String(index + 1).padStart(2, "0")}</span>
                <span className="flex flex-col">
                  <span className="text-sm font-medium text-fg">{lesson.title}</span>
                  <span className="text-xs text-muted">{ready ? lesson.summary : `${lesson.summary} · in preparation`}</span>
                </span>
              </>
            );
            return (
              <li key={lesson.id}>
                {ready ? (
                  <a href={`#${lesson.id}`} className="flex items-start gap-3 rounded-lg border border-line px-3 py-2 hover:border-accent focus-visible:outline-2 focus-visible:outline-accent">
                    {inner}
                  </a>
                ) : (
                  <div className="flex items-start gap-3 rounded-lg border border-dashed border-line px-3 py-2 opacity-70">{inner}</div>
                )}
              </li>
            );
          })}
        </ol>
      </section>

      {first && (
        <p>
          <a
            href={`#${first.id}`}
            className="inline-flex rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
          >
            Start lesson 1 →
          </a>
        </p>
      )}
    </article>
  );
}
