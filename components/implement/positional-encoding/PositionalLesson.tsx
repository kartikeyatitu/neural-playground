import Link from "next/link";
import type { ReactNode } from "react";
import { CodeBlock } from "@/components/implement/shared/CodeBlock";
import { KnowledgeCheck } from "@/components/implement/shared/KnowledgeCheck";
import { DataTable } from "@/components/learn/lesson/DataTable";
import { FlowDiagram } from "@/components/learn/lesson/FlowDiagram";
import { FormulaBlock } from "@/components/learn/lesson/FormulaBlock";
import { MatrixDiagram } from "@/components/learn/lesson/MatrixDiagram";
import { RichText } from "@/components/learn/lesson/RichText";
import { VectorPlot } from "@/components/learn/lesson/VectorPlot";
import { CODE_SNIPPETS } from "@/content/implement/positional-encoding/code-snippets.generated";
import type { LessonFigure, PositionalLessonContent } from "@/content/implement/positional-encoding/course-lessons";
import { isHrefAvailable } from "@/content/module-registry";
import { EXERCISES } from "@/lib/positional-course/registry";
import { CandidateExercise } from "./CandidateExercise";
import { LessonRunner } from "./LessonRunner";
import { ReferenceTests } from "./ReferenceTests";

function Part({ title, kicker, children }: { title: string; kicker?: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-3">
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
    <div className="flex flex-col gap-1.5">
      <p className="text-xs text-muted">{caption}</p>
      <CodeBlock code={snippet.code} title={snippet.file} language="typescript" />
    </div>
  );
}

/** A flow, vector plot or table, drawn with the Learn lesson's components. */
function Figure({ id, figure }: { id: string; figure: LessonFigure }) {
  if (figure.kind === "flow") {
    return (
      <div className="rounded-2xl border border-line">
        <FlowDiagram caption={figure.caption} steps={figure.steps} {...(figure.note ? { note: figure.note } : {})} />
      </div>
    );
  }
  if (figure.kind === "vectors") {
    return (
      <div className="rounded-2xl border border-line">
        <VectorPlot
          id={id}
          caption={figure.caption}
          axisLabels={figure.axisLabels}
          points={figure.points}
          {...(figure.fromOrigin ? { fromOrigin: true } : {})}
          {...(figure.arrows ? { arrows: figure.arrows } : {})}
          {...(figure.angle ? { angle: figure.angle } : {})}
          {...(figure.note ? { note: figure.note } : {})}
        />
      </div>
    );
  }
  return <DataTable id={id} caption={figure.caption} columns={figure.columns} rows={figure.rows} />;
}

/**
 * One Positional Encoding Implement lesson. A Server Component: text, formulas and code are
 * static; the runner, tests, exercise and quiz are client islands driven by
 * lib/positional-course/registry.ts.
 */
export function PositionalLesson({ lesson, number, total }: { lesson: PositionalLessonContent; number: number; total: number }) {
  // The exercise's candidate sources are read here, on the server, and passed down as text.
  const sources = EXERCISES[lesson.id].candidates.map((candidate) => ({
    id: candidate.id,
    file: CODE_SNIPPETS[candidate.snippet]?.file ?? "",
    code: CODE_SNIPPETS[candidate.snippet]?.code ?? "",
  }));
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
      </header>

      <Part title="The idea">
        {lesson.concept.map((paragraph) => (
          <p key={paragraph} className="text-base leading-7 text-muted">
            <RichText text={paragraph} />
          </p>
        ))}
        {lesson.formula && (
          <div className="rounded-2xl border border-line">
            <FormulaBlock caption={lesson.formula.caption} expression={lesson.formula.expression} where={lesson.formula.where} />
          </div>
        )}
        {lesson.ideaFigures?.map((figure, i) => (
          <Figure key={figure.caption} id={`${lesson.id}-idea-${i}`} figure={figure} />
        ))}
      </Part>

      <Part title="Worked example" kicker="computed by the lesson’s code">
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
                  <th scope="row" className="px-3 py-2 font-medium text-fg">{row.label}</th>
                  <td className="px-3 py-2 text-muted">{row.working}</td>
                  <td className="px-3 py-2 font-semibold break-words text-blue-300">{row.result}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {lesson.matrix && (
          <div className="rounded-2xl border border-line">
            <MatrixDiagram
              id={`${lesson.id}-matrix`}
              caption={lesson.matrix.caption}
              rowLabels={lesson.matrix.rowLabels}
              columnLabels={lesson.matrix.columnLabels}
              values={lesson.matrix.values}
              note={lesson.matrix.note}
            />
          </div>
        )}
        {lesson.workedFigures?.map((figure, i) => (
          <Figure key={figure.caption} id={`${lesson.id}-worked-${i}`} figure={figure} />
        ))}
        <p className="text-sm leading-6 text-muted">
          <RichText text={lesson.interpretation} />
        </p>
      </Part>

      <Part title="TypeScript implementation" kicker="code you read">
        <p className="text-sm leading-6 text-muted">The exact source of the functions this lesson runs, copied at build time and checked by a test.</p>
        {lesson.code.map((item) => (
          <Snippet key={item.snippet} name={item.snippet} caption={item.caption} />
        ))}
        {lesson.sharedCode.length > 0 && (
          <details className="rounded-xl border border-line bg-canvas/40 px-4 py-3 text-sm">
            <summary className="cursor-pointer rounded text-blue-300 hover:text-blue-200 focus-visible:outline-2 focus-visible:outline-accent">
              Show the shared code these functions call
            </summary>
            <div className="mt-3 flex flex-col gap-4">
              {lesson.sharedCode.map((item) => (
                <Snippet key={item.snippet} name={item.snippet} caption={item.caption} />
              ))}
            </div>
          </details>
        )}
      </Part>

      <Part title="The important lines">
        <ol className="flex flex-col gap-3">
          {lesson.keyLines.map((item) => (
            <li key={item.line} className="flex min-w-0 flex-col gap-1.5 rounded-xl border border-line bg-canvas/40 p-3">
              <code className="block rounded-lg bg-canvas px-3 py-2 font-mono text-[13px] break-words whitespace-pre-wrap text-fg">{item.line}</code>
              <p className="text-sm leading-6 text-muted">
                <RichText text={item.explanation} />
              </p>
            </li>
          ))}
        </ol>
      </Part>

      <Part title="Run it on your input" kicker="code that runs">
        <LessonRunner lessonId={lesson.id} />
      </Part>

      <Part title="Tests: inputs and expected outputs" kicker="test cases">
        <ReferenceTests lessonId={lesson.id} />
      </Part>

      <Part title="Exercise: find the correct implementation">
        <CandidateExercise lessonId={lesson.id} sources={sources} />
      </Part>

      <Part title="Knowledge check">
        <KnowledgeCheck questions={lesson.quiz} />
      </Part>
    </article>
  );
}
