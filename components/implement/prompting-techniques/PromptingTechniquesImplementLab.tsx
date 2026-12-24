import { CourseNavigator } from "@/components/implement/shared/CourseNavigator";
import { CourseProgressProvider } from "@/components/implement/shared/CourseProgress";
import { GuidedLesson } from "@/components/implement/shared/GuidedLesson";
import { Callout } from "@/components/learn/lesson/Callout";
import { CODE_SNIPPETS } from "@/content/implement/prompting-techniques/code-snippets.generated";
import { PT_INTRODUCTION, PT_LESSONS } from "@/content/implement/prompting-techniques/lessons";
import { TECHNIQUE_RUNNERS } from "@/lib/prompting-course/techniques-registry";
import { LessonRunner, ReferenceTests } from "./ReferenceTests";

function Introduction() {
  return (
    <div className="flex flex-col gap-4">
      {PT_INTRODUCTION.problem.map((paragraph) => (
        <p key={paragraph} className="text-base leading-7 text-muted">
          {paragraph}
        </p>
      ))}
      <p className="text-sm font-medium text-fg">What you will read and run</p>
      <ol className="flex list-decimal flex-col gap-1 pl-5 text-sm leading-6 text-muted">
        {PT_INTRODUCTION.build.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ol>
      <p className="text-sm leading-6 text-muted">
        Each lesson has the real code, a line-by-line walkthrough, the data flow, a worked example computed by the code, complexity, alternatives, tests you can run, exercises and a knowledge
        check. Seven lessons also run their code on input you type.
      </p>
    </div>
  );
}

/**
 * The Prompting Techniques Implement experience. A Server Component: lessons render here and are
 * handed to the shared client navigator (the URL hash selects the lesson).
 */
export function PromptingTechniquesImplementLab() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Prompting Techniques Implementation Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Implement the techniques in TypeScript: typed demonstrations, derived techniques, formatting, personas, contrastive sets, safe delimiters, decomposition, immutable lists, deterministic
          validators, a bounded retry loop, decision rules, answer extraction, self-consistency voting, arithmetic checks and an async chain executor.
        </p>
      </header>
      <Callout
        tone="note"
        title="How the code runs"
        text="Lessons show the exact source of TypeScript modules compiled into this app. “Run” and “Run tests” call those functions in your browser; Vitest runs the same test cases. Your typed input is read as text and never evaluated, and no model or API is called."
      />
      <CourseProgressProvider>
        <CourseNavigator
          lessons={[
            { id: "how-this-lab-works", number: 0, title: "How this lab works", summary: "What you read, what runs, what is tested", body: <Introduction /> },
            ...PT_LESSONS.map((lesson, index) => ({
              id: lesson.id,
              number: index + 1,
              title: lesson.title,
              summary: lesson.summary,
              body: (
                <GuidedLesson
                  lesson={lesson}
                  number={index + 1}
                  total={PT_LESSONS.length}
                  snippets={CODE_SNIPPETS}
                  tests={<ReferenceTests lessonId={lesson.id} />}
                  {...(TECHNIQUE_RUNNERS[lesson.id] ? { runner: <LessonRunner lessonId={lesson.id} /> } : {})}
                />
              ),
            })),
          ]}
        />
      </CourseProgressProvider>
    </div>
  );
}
