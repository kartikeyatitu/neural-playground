import Link from "next/link";
import type { ReactNode } from "react";
import { MathText } from "@/components/multi-head/ui";
import type { TracedCourseIntroduction as Intro } from "@/content/implement/types";

const STEPS = [
  { title: "Read and picture", text: "The idea, the equations, the shapes, and where the lesson's function sits in the pipeline." },
  { title: "Watch the code run", text: "Step through the real function line by line, with the data each line touches." },
  { title: "Find the correct version", text: "Three implementations; run them against fixed cases and find the one without a bug." },
  { title: "Read, run and test", text: "The library's exact source with a walkthrough, the concepts it uses, its complexity, a runner for your input and the reference tests." },
];

/**
 * The introduction of a traced Implement course (Modules 06–08): what is built, the pipeline, how a
 * lesson works, the programming concepts, the complexity conventions, simplifications and the outline.
 */
export function TracedCourseIntroduction({
  intro,
  lessons,
  learn,
  diagram,
}: {
  intro: Intro;
  lessons: readonly { id: string; title: string; summary: string; chapter?: string }[];
  learn: { href: string; title: string };
  diagram: ReactNode;
}) {
  const body = lessons.filter((l) => l.chapter !== undefined);
  const chapters = body.map((l) => l.chapter ?? "").filter((c, i, all) => all.indexOf(c) === i);
  const h = "text-base font-semibold text-fg";
  return (
    <article className="flex min-w-0 flex-col gap-8">
      <section className="flex flex-col gap-3" aria-label="What you will build">
        <h4 className={h}>What you will build</h4>
        {intro.problem.map((p) => (
          <p key={p} className="text-base leading-7 text-muted">
            <MathText text={p} />
          </p>
        ))}
        <ul className="flex list-disc flex-col gap-1.5 pl-5 text-sm leading-6 text-muted marker:text-line">
          {intro.build.map((b) => (
            <li key={b}>
              <MathText text={b} />
            </li>
          ))}
        </ul>
        <p className="text-sm leading-6 text-muted">
          New to the idea? Start with the{" "}
          <Link href={learn.href} className="rounded text-blue-300 underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-accent">
            {learn.title} Learn lesson
          </Link>
          .
        </p>
      </section>
      <section className="flex flex-col gap-3" aria-label="The pipeline you will implement">
        <h4 className={h}>The pipeline you will implement</h4>
        {diagram}
      </section>
      <section className="flex flex-col gap-3" aria-label="How each lesson works">
        <h4 className={h}>How each lesson works</h4>
        <ol className="grid gap-3 sm:grid-cols-2">
          {STEPS.map((s, i) => (
            <li key={s.title} className="flex flex-col gap-1.5 rounded-xl border border-line bg-canvas/40 p-4">
              <span className="text-sm font-medium text-fg">
                <span className="mr-2 font-mono text-xs text-blue-300">{i + 1}</span>
                {s.title}
              </span>
              <span className="text-sm leading-6 text-muted">{s.text}</span>
            </li>
          ))}
        </ol>
        <p className="rounded-xl border border-amber-300/40 bg-amber-300/5 px-4 py-3 text-sm leading-6 text-muted">
          <span className="font-medium text-fg">What you cannot do here: </span>
          type your own code and run it. Nothing on these pages evaluates text as code; you change inputs and choose between compiled implementations.
        </p>
      </section>
      <section className="flex flex-col gap-3" aria-label="JavaScript and TypeScript in this course">
        <h4 className={h}>JavaScript and TypeScript in this course, and why</h4>
        <dl className="grid gap-3 sm:grid-cols-2">
          {intro.concepts.map((c) => (
            <div key={c.name} className="flex flex-col gap-1 rounded-xl border border-line bg-canvas/40 p-3">
              <dt className="text-sm font-medium text-fg">{c.name}</dt>
              <dd className="text-sm leading-6 text-muted">
                <MathText text={c.why} />
              </dd>
            </div>
          ))}
        </dl>
      </section>
      <section className="flex flex-col gap-3" aria-label="Complexity and simplifications">
        <h4 className={h}>How complexity is stated, and what is simplified</h4>
        <ul className="flex list-disc flex-col gap-1.5 pl-5 text-sm leading-6 text-muted marker:text-line">
          {[...intro.complexity, ...intro.simplified].map((s) => (
            <li key={s}>
              <MathText text={s} />
            </li>
          ))}
        </ul>
      </section>
      <section className="flex flex-col gap-4" aria-label="Course outline">
        <h4 className={h}>Course outline</h4>
        {chapters.map((chapter) => (
          <div key={chapter} className="flex flex-col gap-2">
            <p className="text-sm font-medium text-fg">Chapter {chapter}</p>
            <ol className="flex flex-col gap-2">
              {body
                .filter((l) => l.chapter === chapter)
                .map((l) => (
                  <li key={l.id}>
                    <a href={`#${l.id}`} className="flex items-start gap-3 rounded-lg border border-line px-3 py-2 hover:border-accent focus-visible:outline-2 focus-visible:outline-accent">
                      <span className="font-mono text-xs leading-5 text-blue-300">{String(body.indexOf(l) + 1).padStart(2, "0")}</span>
                      <span className="flex flex-col">
                        <span className="text-sm font-medium text-fg">{l.title}</span>
                        <span className="text-xs text-muted">
                          <MathText text={l.summary} />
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
