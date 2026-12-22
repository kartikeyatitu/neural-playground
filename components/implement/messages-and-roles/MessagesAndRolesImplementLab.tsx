import { CourseNavigator } from "@/components/implement/shared/CourseNavigator";
import { CourseProgressProvider } from "@/components/implement/shared/CourseProgress";
import { GuidedLesson } from "@/components/implement/shared/GuidedLesson";
import { Callout } from "@/components/learn/lesson/Callout";
import { CODE_SNIPPETS } from "@/content/implement/messages-and-roles/code-snippets.generated";
import { MR_INTRODUCTION, MR_LESSONS } from "@/content/implement/messages-and-roles/lessons";
import { ReferenceTests } from "./ReferenceTests";

/** The introduction, shown as lesson 00. */
function Introduction() {
  return (
    <div className="flex flex-col gap-4">
      {MR_INTRODUCTION.problem.map((paragraph) => (
        <p key={paragraph} className="text-base leading-7 text-muted">
          {paragraph}
        </p>
      ))}
      <p className="text-sm font-medium text-fg">What you will read and run</p>
      <ol className="flex list-decimal flex-col gap-1 pl-5 text-sm leading-6 text-muted">
        {MR_INTRODUCTION.build.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ol>
      <p className="text-sm leading-6 text-muted">
        Each lesson has the real code, a line-by-line walkthrough, the data flow, a worked example computed by the code, alternatives, tests you can run, exercises and a
        knowledge check.
      </p>
    </div>
  );
}

/**
 * The Messages and Roles Implement experience. A Server Component: lessons render here and are handed to the
 * shared client navigator (the URL hash selects the lesson).
 */
export function MessagesAndRolesImplementLab() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Messages and Roles Implementation Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Implement the message builder in TypeScript and React: discriminated unions, stable IDs, immutable updates, derived requests, validation, JSON and accessible reordering.
        </p>
      </header>

      <Callout
        tone="note"
        title="How the code runs"
        text="Lessons show the exact source of TypeScript modules compiled into this app. “Run tests” calls those functions in your browser on fixed inputs; Vitest runs the same cases. You never type code that runs: nothing is evaluated from text, and no model or API is called."
      />

      <CourseProgressProvider>
        <CourseNavigator
          lessons={[
            { id: "how-this-lab-works", number: 0, title: "How this lab works", summary: "What you read, what runs, what is tested", body: <Introduction /> },
            ...MR_LESSONS.map((lesson, index) => ({
              id: lesson.id,
              number: index + 1,
              title: lesson.title,
              summary: lesson.summary,
              body: <GuidedLesson lesson={lesson} number={index + 1} total={MR_LESSONS.length} snippets={CODE_SNIPPETS} tests={<ReferenceTests lessonId={lesson.id} />} />,
            })),
          ]}
        />
      </CourseProgressProvider>
    </div>
  );
}
