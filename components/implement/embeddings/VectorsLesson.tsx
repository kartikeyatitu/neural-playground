import type { ReactNode } from "react";
import { CodeBlock } from "@/components/implement/shared/CodeBlock";
import { KnowledgeCheck } from "@/components/implement/shared/KnowledgeCheck";
import { RichText } from "@/components/learn/lesson/RichText";
import { CODE_SNIPPETS } from "@/content/implement/embeddings/code-snippets.generated";
import { VECTORS_LESSON } from "@/content/implement/embeddings/lessons";
import { DotProductExercise } from "./DotProductExercise";
import { ReferenceTests } from "./ReferenceTests";
import { VectorPlayground } from "./VectorPlayground";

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

/**
 * Lesson 1: understanding and creating vectors. A Server Component: text and code are
 * static; the playground, tests, exercise and quiz are client islands.
 */
export function VectorsLesson({ number, total }: { number: number; total: number }) {
  const lesson = VECTORS_LESSON;
  return (
    <article className="flex min-w-0 flex-col gap-8">
      <header className="flex flex-col gap-3">
        <p className="font-mono text-xs tracking-wide text-blue-300 uppercase">
          Lesson {String(number).padStart(2, "0")} of {String(total).padStart(2, "0")}
        </p>
        <div className="rounded-xl border-l-2 border-accent bg-surface/60 px-4 py-3">
          <p className="text-sm font-medium text-fg">Learning objectives</p>
          <ul className="mt-1 flex list-disc flex-col gap-1 pl-5 text-sm leading-6 text-muted">
            {lesson.objectives.map((objective) => (
              <li key={objective}>{objective}</li>
            ))}
          </ul>
        </div>
      </header>

      <Part title="The idea">
        {lesson.concept.map((paragraph) => (
          <p key={paragraph} className="text-base leading-7 text-muted">
            <RichText text={paragraph} />
          </p>
        ))}
      </Part>

      <Part title="Worked example" kicker="computed by the lesson’s code">
        <div className="overflow-x-auto rounded-xl border border-line focus-visible:outline-2 focus-visible:outline-accent" role="region" aria-label="Worked example" tabIndex={0}>
          <table className="w-full min-w-[28rem] text-left text-sm">
            <thead className="bg-canvas text-xs text-muted">
              <tr>
                <th scope="col" className="px-3 py-2 font-medium">Quantity</th>
                <th scope="col" className="px-3 py-2 font-medium">Working</th>
                <th scope="col" className="px-3 py-2 font-medium">Result</th>
              </tr>
            </thead>
            <tbody className="font-mono">
              {lesson.worked.map((row) => (
                <tr key={row.label} className="border-t border-line">
                  <th scope="row" className="px-3 py-2 font-medium text-fg">{row.label}</th>
                  <td className="px-3 py-2 text-muted">{row.working}</td>
                  <td className="px-3 py-2 font-semibold text-blue-300">{row.result}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-sm leading-6 text-muted">{lesson.interpretation}</p>
      </Part>

      <Part title="TypeScript implementation" kicker="code you read">
        <p className="text-sm leading-6 text-muted">
          This is the exact source of <code className="font-mono text-blue-300">lib/embeddings-course/vectors.ts</code>, copied at
          build time and checked by a test, so it cannot drift from the code that runs.
        </p>
        {lesson.code.map((item) => (
          <Snippet key={item.snippet} name={item.snippet} caption={item.caption} />
        ))}
        <details className="rounded-xl border border-line bg-canvas/40 px-4 py-3 text-sm">
          <summary className="cursor-pointer rounded text-blue-300 hover:text-blue-200 focus-visible:outline-2 focus-visible:outline-accent">
            Show the shared code these functions call
          </summary>
          <div className="mt-3 flex flex-col gap-4">
            <p className="text-sm leading-6 text-muted">
              The arithmetic is not repeated in the course: it is the same code the Learn lesson and the Experiment use.
            </p>
            {lesson.sharedCode.map((item) => (
              <Snippet key={item.snippet} name={item.snippet} caption={item.caption} />
            ))}
          </div>
        </details>
      </Part>

      <Part title="Run it on your input" kicker="code that runs">
        <VectorPlayground />
      </Part>

      <Part title="Tests: inputs and expected outputs" kicker="test cases">
        <ReferenceTests lessonId="vectors" />
      </Part>

      <Part title="Exercise: build dotProduct">
        <DotProductExercise lessonId={lesson.id} />
      </Part>

      <Part title="Knowledge check">
        <KnowledgeCheck questions={lesson.quiz} />
      </Part>
    </article>
  );
}
