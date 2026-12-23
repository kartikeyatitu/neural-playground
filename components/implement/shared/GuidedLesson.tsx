import Link from "next/link";
import type { ReactNode } from "react";
import { CodeBlock } from "@/components/implement/shared/CodeBlock";
import { KnowledgeCheck } from "@/components/implement/shared/KnowledgeCheck";
import { RichText } from "@/components/learn/lesson/RichText";
import type { GuidedLessonContent } from "@/content/implement/types";
import { isHrefAvailable } from "@/content/module-registry";

export interface CodeSnippet {
  file: string;
  code: string;
}

function Part({ title, kicker, children }: { title: string; kicker?: string; children: ReactNode }) {
  return (
    <section className="flex min-w-0 flex-col gap-3">
      <h4 className="flex flex-wrap items-baseline gap-2 text-base font-semibold text-fg">
        {title}
        {kicker && <span className="rounded-md border border-line px-1.5 py-0.5 text-xs font-normal text-muted">{kicker}</span>}
      </h4>
      {children}
    </section>
  );
}

const Prose = ({ text, className = "text-base leading-7 text-muted" }: { text: string; className?: string }) => (
  <p className={className}>
    <RichText text={text} />
  </p>
);

/**
 * One guided Implement lesson (Prompt Engineering modules). A Server Component: text and code are
 * static; the tests and the knowledge check are client islands. The module passes its tests in as a
 * slot, because functions cannot be passed from a Server Component to a Client Component.
 */
export function GuidedLesson<Id extends string>({
  lesson,
  number,
  total,
  snippets,
  tests,
  runner,
}: {
  lesson: GuidedLessonContent<Id>;
  number: number;
  total: number;
  snippets: Readonly<Record<string, CodeSnippet>>;
  tests: ReactNode;
  /** Optional: the lesson's code run on the learner's own typed input. */
  runner?: ReactNode;
}) {
  const related = lesson.related.filter((link) => isHrefAvailable(link.href));

  return (
    <article className="flex min-w-0 flex-col gap-8">
      <header className="flex flex-col gap-3">
        <p className="font-mono text-xs tracking-wide text-blue-300 uppercase">
          Lesson {String(number).padStart(2, "0")} of {String(total).padStart(2, "0")}
        </p>
        <div className="rounded-xl border-l-2 border-accent bg-canvas/60 px-4 py-3">
          <p className="text-sm font-medium text-fg">Learning objectives</p>
          <ul className="mt-1 flex list-disc flex-col gap-1 pl-5 text-sm leading-6 text-muted">
            {lesson.objectives.map((objective) => (
              <li key={objective}>
                <RichText text={objective} />
              </li>
            ))}
          </ul>
        </div>
      </header>

      <Part title="The problem and the approach">
        {lesson.concept.map((paragraph) => (
          <Prose key={paragraph} text={paragraph} />
        ))}
        {related.length > 0 && (
          <ul className="flex flex-wrap gap-2" aria-label="Related pages">
            {related.map((link) => (
              <li key={link.href}>
                <Link href={link.href} className="inline-flex rounded-lg border border-line px-2.5 py-1 text-xs text-blue-300 hover:border-accent focus-visible:outline-2 focus-visible:outline-accent">
                  {link.label} →
                </Link>
              </li>
            ))}
          </ul>
        )}
      </Part>

      <Part title="The code" kicker="the real source">
        <p className="text-sm leading-6 text-muted">Copied from the source files at build time; a test fails if a copy is stale.</p>
        {lesson.code.map((item) => {
          const snippet = snippets[item.snippet];
          return snippet ? (
            <div key={item.snippet} className="flex min-w-0 flex-col gap-1.5">
              <p className="text-xs text-muted">{item.caption}</p>
              <CodeBlock code={snippet.code} title={snippet.file} language="typescript" />
            </div>
          ) : null;
        })}
      </Part>

      <Part title="Line by line">
        <ol className="flex flex-col gap-3">
          {lesson.walkthrough.map((item, index) => (
            <li key={`${item.snippet}-${index}`} className="flex min-w-0 flex-col gap-1.5 rounded-xl border border-line bg-canvas/40 p-3">
              <span className="font-mono text-[11px] text-muted">{snippets[item.snippet]?.file}</span>
              <code className="block overflow-x-auto rounded-lg bg-canvas px-3 py-2 font-mono text-[13px] whitespace-pre text-fg">{item.line.trim()}</code>
              <Prose text={item.explanation} className="text-sm leading-6 text-muted" />
            </li>
          ))}
        </ol>
      </Part>

      <Part title="How the data flows">
        <ol className="flex flex-col gap-2">
          {lesson.dataFlow.map((step, index) => (
            <li key={step} className="flex gap-3 text-sm leading-6 text-muted">
              <span aria-hidden="true" className="mt-0.5 flex size-5 shrink-0 items-center justify-center rounded-full bg-accent/20 font-mono text-[11px] text-blue-300">
                {index + 1}
              </span>
              <span>
                <RichText text={step} />
              </span>
            </li>
          ))}
        </ol>
      </Part>

      <Part title="Worked example" kicker="computed by the code above">
        <div className="overflow-x-auto rounded-xl border border-line focus-visible:outline-2 focus-visible:outline-accent" role="region" aria-label={lesson.worked.caption} tabIndex={0}>
          <table className="w-full min-w-[34rem] text-left text-sm">
            <caption className="bg-canvas px-3 py-2 text-left text-xs text-muted">{lesson.worked.caption}</caption>
            <thead className="bg-canvas text-xs text-muted">
              <tr>
                <th scope="col" className="px-3 py-2 font-medium">Call</th>
                <th scope="col" className="px-3 py-2 font-medium">Why</th>
                <th scope="col" className="px-3 py-2 font-medium">Result</th>
              </tr>
            </thead>
            <tbody className="font-mono">
              {lesson.worked.rows.map((row) => (
                <tr key={row.label} className="border-t border-line align-top">
                  <th scope="row" className="px-3 py-2 font-medium break-words text-fg">{row.label}</th>
                  <td className="px-3 py-2 font-sans break-words text-muted">{row.working}</td>
                  <td className="px-3 py-2 break-all whitespace-pre-wrap text-blue-300">{row.result}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Part>

      <Part title="JavaScript, TypeScript and React used here">
        <dl className="grid gap-3 sm:grid-cols-2">
          {lesson.concepts.map((concept) => (
            <div key={concept.name} className="flex flex-col gap-1 rounded-xl border border-line bg-canvas/40 p-3">
              <dt className="text-sm font-medium text-fg">
                <RichText text={concept.name} />
              </dt>
              <dd className="text-sm leading-6 text-muted">
                <RichText text={concept.why} />
              </dd>
            </div>
          ))}
        </dl>
      </Part>

      {lesson.complexity && (
        <Part title="Complexity">
          <dl className="grid gap-2 text-sm sm:grid-cols-3">
            {(
              [
                ["Time", lesson.complexity.time],
                ["Auxiliary space (extra memory, excluding inputs and the returned result)", lesson.complexity.auxiliary],
                ["Total space (auxiliary plus the returned result; inputs excluded)", lesson.complexity.total],
              ] as const
            ).map(([label, value]) => (
              <div key={label} className="flex flex-col gap-1 rounded-xl border border-line bg-canvas/40 p-3">
                <dt className="text-xs font-medium text-muted">{label}</dt>
                <dd className="leading-6 text-fg">
                  <RichText text={value} />
                </dd>
              </div>
            ))}
          </dl>
          {lesson.complexity.note && <Prose text={lesson.complexity.note} className="text-sm leading-6 text-muted" />}
        </Part>
      )}

      <Part title="Alternatives and trade-offs">
        <ul className="flex flex-col gap-2">
          {lesson.alternatives.map((item) => (
            <li key={item.option} className="flex flex-col gap-0.5 rounded-xl border border-line bg-canvas/40 px-4 py-2.5">
              <span className="text-sm font-medium text-fg">
                <RichText text={item.option} />
              </span>
              <span className="text-sm leading-6 text-muted">
                <RichText text={item.tradeOff} />
              </span>
            </li>
          ))}
        </ul>
      </Part>

      {runner && (
        <Part title="Run it on your input" kicker="code that runs">
          {runner}
        </Part>
      )}

      <Part title="Tests: inputs and expected outputs" kicker="runs the real functions">
        {tests}
      </Part>

      <Part title="Exercises">
        <ol className="flex flex-col gap-3">
          {lesson.exercises.map((exercise) => (
            <li key={exercise.task} className="flex flex-col gap-2 rounded-xl border border-line bg-canvas/40 p-4">
              <Prose text={exercise.task} className="text-sm leading-6 text-fg" />
              <details className="text-sm">
                <summary className="cursor-pointer rounded text-blue-300 focus-visible:outline-2 focus-visible:outline-accent">Hint</summary>
                <Prose text={exercise.hint} className="mt-1 text-sm leading-6 text-muted" />
              </details>
              <details className="text-sm">
                <summary className="cursor-pointer rounded text-blue-300 focus-visible:outline-2 focus-visible:outline-accent">Show a solution</summary>
                <Prose text={exercise.solution} className="mt-1 text-sm leading-6 text-muted" />
              </details>
            </li>
          ))}
        </ol>
      </Part>

      <Part title="Common mistakes and their consequences">
        <ul className="flex flex-col gap-2">
          {lesson.mistakes.map((item) => (
            <li key={item.mistake} className="flex flex-col gap-0.5 rounded-xl border-l-2 border-amber-400 bg-canvas/40 px-4 py-2.5">
              <span className="text-sm font-medium text-fg">
                <RichText text={item.mistake} />
              </span>
              <span className="text-sm leading-6 text-muted">
                <RichText text={item.consequence} />
              </span>
            </li>
          ))}
        </ul>
      </Part>

      <Part title="Knowledge check">
        <KnowledgeCheck questions={lesson.quiz} />
      </Part>
    </article>
  );
}
