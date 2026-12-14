"use client";

import { useState } from "react";
import { CodeBlock } from "@/components/implement/shared/CodeBlock";
import { useCourseProgress } from "@/components/implement/shared/CourseProgress";
import {
  EXERCISE_STEPS,
  formatActual,
  formatExpected,
  gradeExercise,
  isComplete,
  missingSteps,
  previewSource,
  type DotProductChoices,
  type StepId,
} from "@/lib/embeddings-course/exercise";

type Grade = ReturnType<typeof gradeExercise>;

const STEP_NUMBER: Record<StepId, number> = { guard: 1, init: 2, accumulate: 3, result: 4 };

/**
 * Assemble dotProduct by choosing one line per step, then run the tests. Every choice maps
 * to compiled code in lib/embeddings-course/exercise.ts; no text is ever evaluated.
 */
export function DotProductExercise({ lessonId }: { lessonId: string }) {
  const progress = useCourseProgress();
  const [choices, setChoices] = useState<Partial<DotProductChoices>>({});
  const [grade, setGrade] = useState<Grade | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  // Option IDs come from EXERCISE_STEPS, so each id is valid for its step.
  const choose = (step: StepId, id: string) => {
    setChoices((current) => ({ ...current, [step]: id }) as Partial<DotProductChoices>);
    setGrade(null); // old results no longer describe this function
    setMessage(null);
  };

  const runTests = () => {
    if (!isComplete(choices)) {
      const missing = missingSteps(choices).map((step) => STEP_NUMBER[step]);
      setGrade(null);
      setMessage(`Choose a line for step${missing.length > 1 ? "s" : ""} ${missing.join(", ")} first.`);
      return;
    }
    const result = gradeExercise(choices);
    setGrade(result);
    setMessage(null);
    if (result.passed === result.total) progress?.complete(lessonId);
  };

  const allPassed = grade !== null && grade.passed === grade.total;

  return (
    <div className="flex flex-col gap-4 rounded-xl border border-line bg-canvas/40 p-4">
      <p className="text-sm leading-6 text-fg">
        Build <code className="font-mono text-blue-300">dotProduct(a, b)</code> by choosing one line for each step. Then run the
        tests: the function you assembled really runs against them.
      </p>

      <div className="flex flex-col gap-3">
        {EXERCISE_STEPS.map((step) => (
          <fieldset key={step.id} className="flex flex-col gap-2 rounded-lg border border-line px-3 pt-1 pb-3">
            <legend className="px-1 text-sm font-medium text-fg">
              <span className="font-mono text-xs text-blue-300">Step {STEP_NUMBER[step.id]}</span> · {step.title}
            </legend>
            <p className="text-xs text-muted">{step.question}</p>
            {step.options.map((option) => (
              <label
                key={option.id}
                className={`flex cursor-pointer items-start gap-2 rounded-lg border px-3 py-2 has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent ${
                  choices[step.id] === option.id ? "border-accent bg-accent/10" : "border-line hover:bg-canvas"
                }`}
              >
                <input
                  type="radio"
                  name={`exercise-${step.id}`}
                  checked={choices[step.id] === option.id}
                  onChange={() => choose(step.id, option.id)}
                  className="mt-1 size-4 shrink-0 accent-accent focus-visible:outline-none"
                />
                <code className="min-w-0 font-mono text-[13px] leading-6 break-words whitespace-pre-wrap text-fg">{option.code}</code>
              </label>
            ))}
          </fieldset>
        ))}
      </div>

      <CodeBlock code={previewSource(choices)} title="Your assembled function" language="typescript" />

      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={runTests}
          className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          Run tests
        </button>
        <button
          type="button"
          onClick={() => {
            setChoices({});
            setGrade(null);
            setMessage(null);
          }}
          className="rounded-lg px-3 py-2 text-sm font-medium text-muted hover:bg-canvas hover:text-fg focus-visible:outline-2 focus-visible:outline-accent"
        >
          Start again
        </button>
        <p role="status" className="text-sm">
          {message && <span className="text-amber-200">{message}</span>}
          {grade && (
            <span className={allPassed ? "text-emerald-300" : "text-amber-200"}>
              {grade.passed} of {grade.total} passed{allPassed ? ": lesson complete ✓" : ""}
            </span>
          )}
        </p>
      </div>

      {grade && (
        <ol aria-label="Test results" className="flex flex-col gap-2">
          {grade.results.map((result) => (
            <li
              key={result.test.call}
              className={`flex flex-col gap-1 rounded-lg border px-3 py-2 ${result.pass ? "border-emerald-400/40" : "border-amber-300/50"}`}
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <code className="min-w-0 font-mono text-sm break-all text-fg">{result.test.call}</code>
                <span className={`shrink-0 text-xs font-medium ${result.pass ? "text-emerald-300" : "text-amber-200"}`}>
                  {result.pass ? "✓ pass" : "✗ fail"}
                </span>
              </div>
              <p className="font-mono text-xs break-all text-muted">
                expected <span className="text-blue-200">{formatExpected(result.test.expected)}</span> · got{" "}
                <span className={result.pass ? "text-fg" : "text-amber-200"}>{formatActual(result.actual)}</span>
              </p>
              <p className="text-xs leading-5 text-muted">{result.explanation}</p>
            </li>
          ))}
        </ol>
      )}

      {allPassed && (
        <p className="rounded-lg border border-emerald-400/40 bg-emerald-400/10 px-3 py-2 text-sm leading-6 text-fg">
          All tests pass. Your function matches the lesson’s <code className="font-mono">dotProduct</code>, which delegates the
          arithmetic to the shared <code className="font-mono">dot</code> and adds empty and NaN checks on top.
        </p>
      )}
    </div>
  );
}
