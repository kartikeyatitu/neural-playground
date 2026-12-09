"use client";

import { useState } from "react";
import { LESSON_TESTS, sameValue, type LessonId } from "@/lib/tokenizer-course/runtime";

type Outcome = { pass: boolean; actual: string };

const show = (value: unknown) => (value === undefined ? "undefined" : JSON.stringify(value));

/** The lesson's test cases. "Run tests" executes them here; Vitest runs the same cases in CI. */
export function LessonTests({ lessonId }: { lessonId: LessonId }) {
  const tests = LESSON_TESTS[lessonId];
  const [outcomes, setOutcomes] = useState<Outcome[] | null>(null);

  const runAll = () =>
    setOutcomes(
      tests.map((test) => {
        try {
          const actual = test.run();
          return { pass: sameValue(actual, test.expected), actual: show(actual) };
        } catch (error) {
          return { pass: false, actual: `threw ${error instanceof Error ? error.name : "error"}` };
        }
      }),
    );

  const passed = outcomes?.filter((outcome) => outcome.pass).length ?? 0;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={runAll}
          className="rounded-lg border border-line px-3 py-1.5 text-sm font-medium text-fg hover:bg-canvas focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          {outcomes ? "Run tests again" : "Run tests"}
        </button>
        <p role="status" className="text-sm text-muted">
          {outcomes ? (
            <span className={passed === tests.length ? "text-emerald-300" : "text-amber-200"}>
              {passed} of {tests.length} passed
            </span>
          ) : (
            `${tests.length} tests, also run by Vitest on every push.`
          )}
        </p>
      </div>
      <ol className="flex flex-col gap-2">
        {tests.map((test, index) => {
          const outcome = outcomes?.[index];
          return (
            <li key={test.call} className="flex flex-col gap-1 rounded-lg border border-line bg-canvas/40 px-3 py-2">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <code className="min-w-0 font-mono text-sm break-all text-fg">{test.call}</code>
                {outcome && (
                  <span className={`shrink-0 text-xs font-medium ${outcome.pass ? "text-emerald-300" : "text-amber-200"}`}>
                    {outcome.pass ? "✓ pass" : "✗ fail"}
                  </span>
                )}
              </div>
              <p className="text-xs text-muted">{test.why}</p>
              <p className="font-mono text-xs break-all text-muted">
                expected <span className="text-blue-200">{show(test.expected)}</span>
                {outcome && !outcome.pass && (
                  <>
                    {" "}
                    · got <span className="text-amber-200">{outcome.actual}</span>
                  </>
                )}
              </p>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
