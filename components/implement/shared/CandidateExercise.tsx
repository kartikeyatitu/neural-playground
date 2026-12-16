"use client";

import { useState } from "react";
import { CodeBlock } from "@/components/implement/shared/CodeBlock";
import { useCourseProgress } from "@/components/implement/shared/CourseProgress";
import { describeCourseExpected, gradeCandidate, type CandidateExercise as CandidateExerciseSpec } from "@/lib/course/course-tests";

export interface CandidateSource {
  id: string;
  file: string;
  code: string;
}

/**
 * "Find the correct implementation": pick one of three real functions and run the tests
 * against it. The source shown for each candidate is the function that runs.
 */
export function CandidateExercise({
  lessonId,
  exercise,
  sources,
}: {
  /** Marked complete in the course progress when every case passes. */
  lessonId: string;
  exercise: CandidateExerciseSpec;
  sources: readonly CandidateSource[];
}) {
  const progress = useCourseProgress();
  const [choice, setChoice] = useState<string | null>(null);
  const [grade, setGrade] = useState<ReturnType<typeof gradeCandidate>>(null);
  const [message, setMessage] = useState<string | null>(null);

  const runTests = () => {
    if (!choice) {
      setMessage("Choose a version first.");
      return;
    }
    const result = gradeCandidate(exercise, choice);
    setGrade(result);
    setMessage(null);
    if (result && result.passed === result.total) progress?.complete(lessonId);
  };
  const allPassed = grade !== null && grade.passed === grade.total;

  return (
    <div className="flex flex-col gap-4 rounded-xl border border-line bg-canvas/40 p-4">
      <p className="text-sm leading-6 text-fg">{exercise.prompt}</p>
      <fieldset className="flex flex-col gap-3">
        <legend className="sr-only">Choose a version</legend>
        {exercise.candidates.map((candidate, index) => {
          const source = sources.find((s) => s.id === candidate.id);
          const selected = choice === candidate.id;
          return (
            <label
              key={candidate.id}
              className={`flex cursor-pointer flex-col gap-2 rounded-xl border p-3 has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent ${
                selected ? "border-accent bg-accent/10" : "border-line hover:bg-canvas"
              }`}
            >
              <span className="flex items-center gap-2 text-sm font-medium text-fg">
                <input
                  type="radio"
                  name={`candidate-${lessonId}`}
                  checked={selected}
                  onChange={() => {
                    setChoice(candidate.id);
                    setGrade(null);
                    setMessage(null);
                  }}
                  className="size-4 accent-accent focus-visible:outline-none"
                />
                Version {index + 1}
              </span>
              {source && <CodeBlock code={source.code} title={source.file} language="typescript" />}
            </label>
          );
        })}
      </fieldset>

      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={runTests}
          className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          Run tests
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
            <li key={result.case.call} className={`flex flex-col gap-1 rounded-lg border px-3 py-2 ${result.pass ? "border-emerald-400/40" : "border-amber-300/50"}`}>
              <div className="flex flex-wrap items-start justify-between gap-2">
                <code className="min-w-0 font-mono text-sm break-all text-fg">{result.case.call}</code>
                <span className={`shrink-0 text-xs font-medium ${result.pass ? "text-emerald-300" : "text-amber-200"}`}>{result.pass ? "✓ pass" : "✗ fail"}</span>
              </div>
              <p className="font-mono text-xs break-all text-muted">
                expected <span className="text-blue-200">{describeCourseExpected(result.case.expected)}</span> · got{" "}
                <span className={result.pass ? "text-fg" : "text-amber-200"}>{result.actual}</span>
              </p>
              <p className="text-xs leading-5 text-muted">{result.explanation}</p>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
