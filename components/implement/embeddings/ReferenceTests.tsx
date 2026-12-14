"use client";

import { useState } from "react";
import { REFERENCE_TESTS, describeExpected, runReferenceTest, type ReferenceOutcome } from "@/lib/embeddings-course/runtime";

/**
 * The lesson's test cases against its real functions. "Run tests" calls them in the browser;
 * Vitest runs the same cases (lib/embeddings-course/runtime.test.ts).
 */
export function ReferenceTests() {
  const [outcomes, setOutcomes] = useState<ReferenceOutcome[] | null>(null);
  const passed = outcomes?.filter((outcome) => outcome.pass).length ?? 0;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={() => setOutcomes(REFERENCE_TESTS.map(runReferenceTest))}
          className="rounded-lg border border-line px-3 py-1.5 text-sm font-medium text-fg hover:bg-canvas focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          {outcomes ? "Run tests again" : "Run tests"}
        </button>
        <p role="status" className="text-sm text-muted">
          {outcomes ? (
            <span className={passed === REFERENCE_TESTS.length ? "text-emerald-300" : "text-amber-200"}>
              {passed} of {REFERENCE_TESTS.length} passed
            </span>
          ) : (
            `${REFERENCE_TESTS.length} tests, also run by Vitest.`
          )}
        </p>
      </div>
      <ol className="flex flex-col gap-2">
        {REFERENCE_TESTS.map((test, index) => {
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
                expected <span className="text-blue-200">{describeExpected(test.expected)}</span>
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
