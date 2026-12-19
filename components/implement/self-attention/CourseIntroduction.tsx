import Link from "next/link";
import { RichText } from "@/components/learn/lesson/RichText";
import { COURSE_LESSONS, INTRODUCTION } from "@/content/implement/self-attention/lessons";
import { moduleHref } from "@/content/module-registry";

/**
 * The first entry in the navigator: what the course builds, how each lesson works, what cannot
 * be done here, what is simplified, and the outline by chapter. A Server Component.
 */
export function CourseIntroduction() {
  const lessons = COURSE_LESSONS.filter((lesson) => lesson.id !== "how-this-lab-works");
  const chapters = lessons.map((lesson) => lesson.chapter ?? "").filter((chapter, i, all) => all.indexOf(chapter) === i);

  return (
    <article className="flex min-w-0 flex-col gap-8">
      <section aria-labelledby="sa-problem-heading" className="flex flex-col gap-3">
        <h4 id="sa-problem-heading" className="text-base font-semibold text-fg">
          What you will build
        </h4>
        {INTRODUCTION.problem.map((paragraph) => (
          <p key={paragraph} className="text-base leading-7 text-muted">
            <RichText text={paragraph} />
          </p>
        ))}
        <ul className="flex list-disc flex-col gap-1.5 pl-5 text-sm leading-6 text-muted marker:text-line">
          {INTRODUCTION.build.map((item) => (
            <li key={item}>
              <RichText text={item} />
            </li>
          ))}
        </ul>
        <p className="text-sm leading-6 text-muted">
          New to the idea? Start with the{" "}
          <Link href={moduleHref("self-attention")} className="rounded text-blue-300 underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-accent">
            Self-Attention Learn lesson
          </Link>
          .
        </p>
      </section>

      <section aria-labelledby="sa-steps-heading" className="flex flex-col gap-3">
        <h4 id="sa-steps-heading" className="text-base font-semibold text-fg">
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
          type your own code and run it. Nothing on these pages evaluates text as code. You change inputs, and the page runs the compiled
          functions shown in each lesson; exercises let you choose between real implementations. To experiment freely, copy the code into your
          own project.
        </p>
      </section>

      <section aria-labelledby="sa-simplified-heading" className="flex flex-col gap-3">
        <h4 id="sa-simplified-heading" className="text-base font-semibold text-fg">
          What is simplified
        </h4>
        <ul className="flex list-disc flex-col gap-1.5 pl-5 text-sm leading-6 text-muted marker:text-line">
          {INTRODUCTION.simplified.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="sa-plan-heading" className="flex flex-col gap-4">
        <h4 id="sa-plan-heading" className="text-base font-semibold text-fg">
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
                        <span className="text-xs text-muted">{lesson.summary}</span>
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
