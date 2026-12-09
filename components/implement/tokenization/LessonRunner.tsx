"use client";

import { useId, useState } from "react";
import { RUNNERS, type LessonId, type RunRow } from "@/lib/tokenizer-course/runtime";
import { RunOutput } from "./RunOutput";

type Result = { ok: true; rows: RunRow[]; input: string } | { ok: false; message: string; input: string };

function execute(lessonId: LessonId, input: string): Result {
  try {
    return { ok: true, rows: RUNNERS[lessonId].run(input), input };
  } catch (error) {
    return { ok: false, message: error instanceof Error ? error.message : String(error), input };
  }
}

/**
 * Runs the lesson's compiled reference implementation on the learner's input.
 * Learners choose inputs, not code: nothing is evaluated from a string.
 */
export function LessonRunner({ lessonId }: { lessonId: LessonId }) {
  const runner = RUNNERS[lessonId];
  const inputId = useId();
  const [input, setInput] = useState(runner.defaultInput);
  const [result, setResult] = useState<Result>(() => execute(lessonId, runner.defaultInput));
  const run = (value: string) => setResult(execute(lessonId, value));

  return (
    <div className="flex flex-col gap-3 rounded-xl border border-line bg-canvas/40 p-4">
      <p className="text-xs leading-5 text-muted">{runner.fixture}</p>
      <form
        className="flex flex-col gap-2 sm:flex-row sm:items-end"
        onSubmit={(event) => {
          event.preventDefault();
          run(input);
        }}
      >
        <div className="flex min-w-0 flex-1 flex-col gap-1.5">
          <label htmlFor={inputId} className="text-sm font-medium text-fg">
            {runner.inputLabel}
          </label>
          <input
            id={inputId}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            maxLength={200}
            spellCheck={false}
            className="w-full rounded-lg border border-line bg-canvas px-3 py-2 font-mono text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent"
          />
        </div>
        <button
          type="submit"
          className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          Run
        </button>
      </form>
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-xs text-muted">Try:</span>
        {runner.samples.map((sample) => (
          <button
            key={sample}
            type="button"
            onClick={() => {
              setInput(sample);
              run(sample);
            }}
            className="rounded-md border border-line px-2 py-0.5 font-mono text-xs text-muted hover:bg-canvas hover:text-fg focus-visible:outline-2 focus-visible:outline-accent"
          >
            {JSON.stringify(sample).slice(1, -1) || "(empty)"}
          </button>
        ))}
      </div>

      <div aria-live="polite" className="flex flex-col gap-3 border-t border-line pt-3">
        <p className="text-xs text-muted">
          Output for <span className="font-mono text-fg">{JSON.stringify(result.input)}</span>
        </p>
        {result.ok ? (
          <dl className="flex flex-col gap-3">
            {result.rows.map((row) => (
              <div key={row.label} className="flex flex-col gap-1">
                <dt className="font-mono text-xs text-blue-300">{row.label}</dt>
                <dd className="min-w-0">
                  <RunOutput value={row.value} />
                </dd>
              </div>
            ))}
          </dl>
        ) : (
          <p className="text-sm text-amber-200">Error: {result.message}</p>
        )}
      </div>
    </div>
  );
}
