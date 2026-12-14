import Link from "next/link";
import { moduleHref } from "@/content/module-registry";
import { PLANNED_LESSONS } from "@/content/implement/embeddings/lessons";

const KINDS = [
  {
    title: "Code you read",
    text: "Each lesson shows TypeScript copied from the real source files at build time. A test fails if the copy and the source ever differ.",
  },
  {
    title: "Code that runs",
    text: "The same functions are compiled into this page. “Run” calls them on the numbers you type; “Run tests” calls them on fixed test cases.",
  },
  {
    title: "Test cases",
    text: "Each test has an input, an answer worked out by hand, and the reason it is right. Vitest runs the same cases on every change.",
  },
] as const;

/** The first entry in the navigator: what this lab is and how its code runs. A Server Component. */
export function CourseIntroduction() {
  return (
    <article className="flex min-w-0 flex-col gap-8">
      <section className="flex flex-col gap-3">
        <p className="text-base leading-7 text-muted">
          Here you build the operations behind embeddings in TypeScript, one lesson at a time: create and check vectors, measure
          them, and later look up embedding rows, compare them and update them. Each lesson pairs a short explanation with real
          code, tests and an exercise.
        </p>
        <p className="text-sm leading-6 text-muted">
          New to embeddings? Start with the{" "}
          <Link href={moduleHref("embeddings")} className="rounded text-blue-300 underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-accent">
            Embeddings Learn lesson
          </Link>
          .
        </p>
      </section>

      <section aria-labelledby="lab-code-heading" className="flex flex-col gap-3">
        <h4 id="lab-code-heading" className="text-base font-semibold text-fg">
          Three kinds of code on these pages
        </h4>
        <dl className="grid gap-3 md:grid-cols-3">
          {KINDS.map((kind) => (
            <div key={kind.title} className="flex flex-col gap-1.5 rounded-xl border border-line bg-canvas/40 p-4">
              <dt className="text-sm font-medium text-fg">{kind.title}</dt>
              <dd className="text-sm leading-6 text-muted">{kind.text}</dd>
            </div>
          ))}
        </dl>
        <p className="rounded-xl border border-amber-300/40 bg-amber-300/5 px-4 py-3 text-sm leading-6 text-muted">
          <span className="font-medium text-fg">What you cannot do here: </span>
          type your own code and run it. Nothing on these pages evaluates text as code. Exercises instead let you assemble a
          function from choices; the page then runs the compiled code that matches your choices. To experiment freely, copy the
          code into your own project.
        </p>
      </section>

      <section aria-labelledby="lab-plan-heading" className="flex flex-col gap-3">
        <h4 id="lab-plan-heading" className="text-base font-semibold text-fg">
          Course outline
        </h4>
        <ol className="flex flex-col gap-2">
          <li className="flex items-start gap-3 rounded-lg border border-accent/50 bg-accent/10 px-3 py-2">
            <span className="font-mono text-xs leading-5 text-blue-300">01</span>
            <span className="flex flex-col">
              <span className="text-sm font-medium text-fg">Understanding and creating vectors</span>
              <span className="text-xs text-muted">Available now</span>
            </span>
          </li>
          {PLANNED_LESSONS.map((lesson, index) => (
            <li key={lesson.title} className="flex items-start gap-3 rounded-lg border border-dashed border-line px-3 py-2">
              <span className="font-mono text-xs leading-5 text-muted">{String(index + 2).padStart(2, "0")}</span>
              <span className="flex flex-col">
                <span className="text-sm text-muted">{lesson.title}</span>
                <span className="text-xs text-muted">Planned, not built yet · {lesson.summary}</span>
              </span>
            </li>
          ))}
        </ol>
      </section>

      <p>
        <a
          href="#vectors"
          className="inline-flex rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          Start lesson 1 →
        </a>
      </p>
    </article>
  );
}
