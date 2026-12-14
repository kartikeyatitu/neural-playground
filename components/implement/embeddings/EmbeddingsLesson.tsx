import Link from "next/link";
import type { ReactNode } from "react";
import { CodeBlock } from "@/components/implement/shared/CodeBlock";
import { KnowledgeCheck } from "@/components/implement/shared/KnowledgeCheck";
import { RichText } from "@/components/learn/lesson/RichText";
import { CODE_SNIPPETS } from "@/content/implement/embeddings/code-snippets.generated";
import type { CourseLessonContent } from "@/content/implement/embeddings/course-lessons";
import { EXERCISES } from "@/lib/embeddings-course/registry";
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

/**
 * One Embeddings Implement lesson (2–7). A Server Component: text and code are static; the
 * runner, tests, exercise and quiz are client islands driven by lib/embeddings-course/registry.ts.
 */
export function EmbeddingsLesson({ lesson, number, total }: { lesson: CourseLessonContent; number: number; total: number }) {
  // The exercise's candidate sources are read here, on the server, and passed down as text.
  const sources = EXERCISES[lesson.id].candidates.map((candidate) => ({
    id: candidate.id,
    file: CODE_SNIPPETS[candidate.snippet]?.file ?? "",
    code: CODE_SNIPPETS[candidate.snippet]?.code ?? "",
  }));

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
        <ul className="flex flex-wrap gap-2" aria-label="Related pages">
          {lesson.related.map((link) => (
            <li key={link.href}>
              <Link href={link.href} className="inline-flex rounded-lg border border-line px-2.5 py-1 text-xs text-blue-300 hover:border-accent focus-visible:outline-2 focus-visible:outline-accent">
                {link.label} →
              </Link>
            </li>
          ))}
        </ul>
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
          <table className="w-full min-w-[30rem] text-left text-sm">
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
        <p className="text-sm leading-6 text-muted">The exact source of the functions this lesson runs, copied at build time and checked by a test.</p>
        {lesson.code.map((item) => (
          <Snippet key={item.snippet} name={item.snippet} caption={item.caption} />
        ))}
        {lesson.sharedCode.length > 0 &&
          (lesson.code.length === 0 ? (
            lesson.sharedCode.map((item) => <Snippet key={item.snippet} name={item.snippet} caption={item.caption} />)
          ) : (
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
          ))}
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
