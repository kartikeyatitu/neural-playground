"use client";

import { useState } from "react";
import { describeCourseExpected, runCourseTest, type CourseOutcome } from "@/lib/embeddings-course/course-tests";
import { COURSE_TESTS, type CourseLessonId } from "@/lib/embeddings-course/registry";

/**
 * The lesson's test cases against its real functions. "Run tests" calls them in the browser;
 * Vitest runs the same cases (lib/embeddings-course/registry.test.ts).
 */
export function ReferenceTests({ lessonId }: { lessonId: CourseLessonId }) {
  const tests = COURSE_TESTS[lessonId];
  const [outcomes, setOutcomes] = useState<CourseOutcome[] | null>(null);
  const passed = outcomes?.filter((outcome) => outcome.pass).length ?? 0;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={() => setOutcomes(tests.map(runCourseTest))}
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
            `${tests.length} tests, also run by Vitest.`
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
              <p className="font-mono text-xs break-all text-muted">
                expected <span className="text-blue-200">{describeCourseExpected(test.expected)}</span>
                {outcome && (
                  <>
                    {" "}
                    · got <span className={outcome.pass ? "text-fg" : "text-amber-200"}>{outcome.actual}</span>
                  </>
                )}
              </p>
              <p className="text-xs leading-5 text-muted">{test.why}</p>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
