import type { ReactNode } from "react";
import { RichText } from "@/components/learn/lesson/RichText";
import { CODE_SNIPPETS } from "@/content/implement/tokenization/code-snippets.generated";
import type { ImplementLesson } from "@/content/implement/tokenization/lessons";
import { CodeBlock } from "@/components/implement/shared/CodeBlock";
import { KnowledgeCheck } from "@/components/implement/shared/KnowledgeCheck";
import { LessonRunner } from "./LessonRunner";
import { LessonTests } from "./LessonTests";

function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-3">
      <h4 className="text-base font-semibold text-fg">{title}</h4>
      {children}
    </section>
  );
}

function Snippet({ name }: { name: string }) {
  const snippet = CODE_SNIPPETS[name];
  if (!snippet) return null;
  return <CodeBlock code={snippet.code} title={snippet.file} language="typescript" />;
}

/**
 * One Implementation Lab lesson. A Server Component: the text and code are static; the
 * runner, tests and knowledge check are small client islands.
 */
export function LessonArticle({ lesson, number }: { lesson: ImplementLesson; number: number }) {
  return (
    <article className="flex min-w-0 flex-col gap-8">
      <header className="flex flex-col gap-3">
        <p className="font-mono text-xs tracking-wide text-blue-300 uppercase">Lesson {String(number).padStart(2, "0")} of 12</p>
        <div className="rounded-xl border-l-2 border-accent bg-surface/60 px-4 py-3">
          <p className="text-sm font-medium text-fg">Learning objective</p>
          <p className="text-sm leading-6 text-muted">
            <RichText text={lesson.objective} />
          </p>
        </div>
      </header>

      <Part title="Problem">
        <p className="text-base leading-7 text-muted">
          <RichText text={lesson.problem} />
        </p>
      </Part>

      <Part title="How it works">
        {lesson.explanation.map((paragraph) => (
          <p key={paragraph} className="text-base leading-7 text-muted">
            <RichText text={paragraph} />
          </p>
        ))}
      </Part>

      <Part title="Step-by-step pseudocode">
        <CodeBlock code={lesson.pseudocode} title="Pseudocode" language="pseudocode" />
      </Part>

      <Part title="TypeScript implementation">
        <p className="text-sm leading-6 text-muted">
          This is the exact code that runs below: it is copied from the source file at build time and checked by a test.
        </p>
        {lesson.code.map((name) => (
          <Snippet key={name} name={name} />
        ))}
      </Part>

      <Part title="Important functions">
        <dl className="grid gap-3 sm:grid-cols-[12rem_minmax(0,1fr)]">
          {lesson.functions.map((fn) => (
            <div key={fn.name} className="contents">
              <dt className="font-mono text-sm text-blue-300">{fn.name}</dt>
              <dd className="text-sm leading-6 text-muted">
                <RichText text={fn.description} />
              </dd>
            </div>
          ))}
        </dl>
      </Part>

      <Part title="Run it on your input">
        <LessonRunner lessonId={lesson.id} />
      </Part>

      <Part title="Tests: inputs and expected outputs">
        <LessonTests lessonId={lesson.id} />
      </Part>

      <Part title="Edge cases">
        <ul className="flex list-disc flex-col gap-1.5 pl-5 text-sm leading-6 text-muted">
          {lesson.edgeCases.map((edgeCase) => (
            <li key={edgeCase}>
              <RichText text={edgeCase} />
            </li>
          ))}
        </ul>
      </Part>

      <Part title="Complexity">
        <dl className="grid gap-x-4 gap-y-2 rounded-xl border border-line bg-canvas/40 p-4 text-sm sm:grid-cols-[6rem_minmax(0,1fr)]">
          <dt className="font-medium text-fg">Time</dt>
          <dd className="text-muted">{lesson.complexity.time}</dd>
          <dt className="font-medium text-fg">Space</dt>
          <dd className="text-muted">{lesson.complexity.space}</dd>
          <dt className="font-medium text-fg">In practice</dt>
          <dd className="text-muted">{lesson.complexity.note}</dd>
        </dl>
      </Part>

      <Part title="Knowledge check">
        <KnowledgeCheck questions={lesson.quiz} />
      </Part>

      <Part title="Coding exercise">
        <div className="flex flex-col gap-3 rounded-xl border border-line bg-canvas/40 p-4">
          <p className="text-sm leading-6 text-fg">
            <RichText text={lesson.exercise.prompt} />
          </p>
          <details className="text-sm">
            <summary className="cursor-pointer rounded text-blue-300 hover:text-blue-200 focus-visible:outline-2 focus-visible:outline-accent">
              Show a hint
            </summary>
            <p className="mt-2 leading-6 text-muted">
              <RichText text={lesson.exercise.hint} />
            </p>
          </details>
          <details className="text-sm">
            <summary className="cursor-pointer rounded text-blue-300 hover:text-blue-200 focus-visible:outline-2 focus-visible:outline-accent">
              Show the solution (tested in the suite above)
            </summary>
            <div className="mt-2">
              <Snippet name={lesson.exercise.solution} />
            </div>
          </details>
        </div>
      </Part>
    </article>
  );
}
