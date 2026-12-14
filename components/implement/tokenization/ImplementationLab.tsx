import { Callout } from "@/components/learn/lesson/Callout";
import { LESSONS } from "@/content/implement/tokenization/lessons";
import { CourseNavigator } from "@/components/implement/shared/CourseNavigator";
import { LessonArticle } from "./LessonArticle";

/**
 * The Tokenization Implement experience: twelve lessons that build tokenizers in TypeScript.
 * A Server Component; every lesson is rendered here and handed to the client navigator.
 */
export function ImplementationLab() {
  return (
    <div className="flex flex-col gap-6">
      <header className="flex flex-col gap-2">
        <h2 className="text-xl font-semibold tracking-tight text-fg sm:text-2xl">Tokenization Implementation Lab</h2>
        <p className="max-w-3xl text-base leading-7 text-muted">
          Build tokenizers step by step in TypeScript: from a vocabulary and encode/decode, through character and word
          tokenizers, to BPE, byte-level BPE, WordPiece and Unigram, special tokens and testing.
        </p>
      </header>

      <Callout
        tone="note"
        title="How the code runs"
        text="Each lesson's code is a real TypeScript module compiled into this app, and the page shows that exact source. `Run` executes it on the input you type, and `Run tests` executes the lesson's test cases in your browser; Vitest runs the same cases on every push. You change inputs, not code: nothing is evaluated from text, so there is no `eval`. To modify the code, copy it into your own project."
      />

      <CourseNavigator
        lessons={LESSONS.map((lesson, index) => ({
          id: lesson.id,
          number: index + 1,
          title: lesson.title,
          summary: lesson.summary,
          body: <LessonArticle lesson={lesson} number={index + 1} />,
        }))}
      />
    </div>
  );
}
