import Link from "next/link";
import type { ReactNode } from "react";
import { CodeBlock } from "@/components/implement/shared/CodeBlock";
import { KnowledgeCheck } from "@/components/implement/shared/KnowledgeCheck";
import { DataTable } from "@/components/learn/lesson/DataTable";
import { MathText } from "@/components/multi-head/ui";
import { CODE_SNIPPETS } from "@/content/implement/multi-head-attention/code-snippets.generated";
import type { MultiHeadLessonContent } from "@/content/implement/multi-head-attention/course-lessons";
import { isHrefAvailable } from "@/content/module-registry";
import { MULTI_HEAD_EXERCISES } from "@/lib/multi-head-course/registry";
import { CandidateExercise } from "./CandidateExercise";
import { CodeTrace } from "@/components/implement/shared/CodeTrace";
import { LayerDiagram } from "./LayerDiagram";
import { LessonRunner } from "./LessonRunner";
import { ReferenceTests } from "./ReferenceTests";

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

function Snippet({ name, caption }: { name: string; caption: string }) {
  const snippet = CODE_SNIPPETS[name];
  if (!snippet) return null;
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <p className="text-xs text-muted">
        <MathText text={caption} />
      </p>
      <CodeBlock code={snippet.code} title={snippet.file} language="typescript" />
    </div>
  );
}

const Prose = ({ text, className = "text-base leading-7 text-muted" }: { text: string; className?: string }) => (
  <p className={className}>
    <MathText text={text} />
  </p>
);

/**
 * One Multi-Head Attention Implement lesson. A Server Component: text, diagrams and code are static;
 * the code trace, exercise, runner, tests and quiz are client islands. Every number shown was
 * computed by lib/attention (see content/implement/multi-head-attention/course-lessons.ts).
 */
export function MultiHeadLesson({ lesson, number, total, chapter }: { lesson: MultiHeadLessonContent; number: number; total: number; chapter?: string }) {
  const sources = MULTI_HEAD_EXERCISES[lesson.id].candidates.map((candidate) => ({
    id: candidate.id,
    file: CODE_SNIPPETS[candidate.snippet]?.file ?? "",
    code: CODE_SNIPPETS[candidate.snippet]?.code ?? "",
  }));
  const related = lesson.related.filter((link) => isHrefAvailable(link.href));
  const traceSource = CODE_SNIPPETS[lesson.trace.snippet];

  return (
    <article className="flex min-w-0 flex-col gap-8">
      <header className="flex flex-col gap-3">
        <p className="font-mono text-xs tracking-wide text-blue-300 uppercase">
          Lesson {String(number).padStart(2, "0")} of {String(total).padStart(2, "0")}
          {chapter ? ` · Chapter ${chapter}` : ""}
        </p>
        <div className="rounded-xl border-l-2 border-accent bg-canvas/60 px-4 py-3">
          <p className="text-sm font-medium text-fg">Learning objectives</p>
          <ul className="mt-1 flex list-disc flex-col gap-1 pl-5 text-sm leading-6 text-muted">
            {lesson.objectives.map((objective) => (
              <li key={objective}>
                <MathText text={objective} />
              </li>
            ))}
          </ul>
        </div>
      </header>

      <Part title="The idea">
        {lesson.concept.map((paragraph) => (
          <Prose key={paragraph} text={paragraph} />
        ))}
      </Part>

      <Part title="Connection to Learn and Experiment">
        <Prose text={lesson.connection} className="text-sm leading-6 text-muted" />
        {related.length > 0 && (
          <ul className="flex flex-wrap gap-2" aria-label="Related pages">
            {related.map((link) => (
              <li key={link.href}>
                <Link href={link.href} className="inline-flex rounded-lg border border-line px-2.5 py-1 text-xs text-blue-300 hover:border-accent focus-visible:outline-2 focus-visible:outline-accent">
                  <MathText text={link.label} /> →
                </Link>
              </li>
            ))}
          </ul>
        )}
      </Part>

      <Part title="The mathematics">
        <figure className="flex flex-col gap-4 rounded-2xl bg-surface p-5 sm:p-6">
          <figcaption className="font-medium text-fg">{lesson.formula.caption}</figcaption>
          <p className="rounded-xl bg-canvas px-4 py-3 font-mono text-[13px] leading-6 break-words whitespace-pre-wrap text-blue-300 sm:text-base sm:leading-7">
            <MathText text={lesson.formula.expression} />
          </p>
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-sm leading-6">
            {lesson.formula.where.map((item) => (
              <div key={item.symbol} className="contents">
                <dt className="font-mono text-fg">
                  <MathText text={item.symbol} />
                </dt>
                <dd className="text-muted">
                  <MathText text={item.meaning} />
                </dd>
              </div>
            ))}
          </dl>
        </figure>
      </Part>

      <Part title="Shapes">
        <DataTable id={`mh-${lesson.id}-shapes`} caption="Every input and output, with its shape" columns={["Name", "Shape", "Meaning"]} rows={lesson.shapes} />
      </Part>

      <Part title="Where this code sits in the layer" kicker="implementation diagram">
        <LayerDiagram caption={lesson.diagram.caption} highlight={lesson.diagram.highlight} />
      </Part>

      <Part title="Worked example" kicker="computed by lib/attention">
        <div className="overflow-x-auto rounded-xl border border-line focus-visible:outline-2 focus-visible:outline-accent" role="region" aria-label="Worked example" tabIndex={0}>
          <table className="w-full min-w-[34rem] text-left text-sm">
            <thead className="bg-canvas text-xs text-muted">
              <tr>
                <th scope="col" className="px-3 py-2 font-medium">Quantity</th>
                <th scope="col" className="px-3 py-2 font-medium">Working</th>
                <th scope="col" className="px-3 py-2 font-medium">Result</th>
              </tr>
            </thead>
            <tbody className="font-mono">
              {lesson.worked.map((row) => (
                <tr key={row.label} className="border-t border-line align-top">
                  <th scope="row" className="px-3 py-2 font-medium text-fg">
                    <MathText text={row.label} />
                  </th>
                  <td className="px-3 py-2 break-words text-muted">
                    <MathText text={row.working} />
                  </td>
                  <td className="px-3 py-2 font-semibold break-words text-blue-300">{row.result}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Prose text={lesson.interpretation} className="text-sm leading-6 text-muted" />
      </Part>

      <Part title="Watch the code run" kicker="step by step">
        {traceSource && <CodeTrace caption={lesson.trace.caption} file={traceSource.file} code={traceSource.code} steps={lesson.trace.steps} />}
      </Part>

      <Part title="Exercise: find the correct implementation" kicker="before the reference code">
        <CandidateExercise lessonId={lesson.id} sources={sources} />
      </Part>

      <Part title="Reference implementation" kicker="the library's code">
        <p className="text-sm leading-6 text-muted">The exact source of the functions this lesson runs, copied at build time and checked by a test.</p>
        {lesson.code.map((item) => (
          <Snippet key={item.snippet} name={item.snippet} caption={item.caption} />
        ))}
        {lesson.sharedCode.length > 0 && (
          <details className="rounded-xl border border-line bg-canvas/40 px-4 py-3 text-sm">
            <summary className="cursor-pointer rounded text-blue-300 hover:text-blue-200 focus-visible:outline-2 focus-visible:outline-accent">Show the shared code these functions call</summary>
            <div className="mt-3 flex flex-col gap-4">
              {lesson.sharedCode.map((item) => (
                <Snippet key={item.snippet} name={item.snippet} caption={item.caption} />
              ))}
            </div>
          </details>
        )}
      </Part>

      <Part title="Line by line">
        <ol className="flex flex-col gap-3">
          {lesson.walkthrough.map((item, index) => (
            <li key={`${item.snippet}-${index}`} className="flex min-w-0 flex-col gap-1.5 rounded-xl border border-line bg-canvas/40 p-3">
              <span className="font-mono text-[11px] text-muted">{CODE_SNIPPETS[item.snippet]?.file}</span>
              <code className="block rounded-lg bg-canvas px-3 py-2 font-mono text-[13px] break-words whitespace-pre-wrap text-fg">{item.line}</code>
              <Prose text={item.explanation} className="text-sm leading-6 text-muted" />
            </li>
          ))}
        </ol>
      </Part>

      <Part title="JavaScript and TypeScript used here">
        <dl className="grid gap-3 sm:grid-cols-2">
          {lesson.concepts.map((concept) => (
            <div key={concept.name} className="flex flex-col gap-1 rounded-xl border border-line bg-canvas/40 p-3">
              <dt className="text-sm font-medium text-fg">
                <MathText text={concept.name} />
              </dt>
              <dd className="text-sm leading-6 text-muted">
                <MathText text={concept.why} />
              </dd>
            </div>
          ))}
        </dl>
      </Part>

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
                <MathText text={value} />
              </dd>
            </div>
          ))}
        </dl>
        <Prose text={lesson.complexity.note} className="text-sm leading-6 text-muted" />
      </Part>

      <Part title="Run it on your input" kicker="code that runs">
        <LessonRunner lessonId={lesson.id} />
      </Part>

      <Part title="Tests: inputs and expected outputs" kicker="test cases">
        <ReferenceTests lessonId={lesson.id} />
      </Part>

      <Part title="Common mistakes and their consequences">
        <ul className="flex flex-col gap-2">
          {lesson.mistakes.map((item) => (
            <li key={item.mistake} className="flex flex-col gap-0.5 rounded-xl border-l-2 border-amber-400 bg-canvas/40 px-4 py-2.5">
              <span className="text-sm font-medium text-fg">
                <MathText text={item.mistake} />
              </span>
              <span className="text-sm leading-6 text-muted">
                <MathText text={item.consequence} />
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
