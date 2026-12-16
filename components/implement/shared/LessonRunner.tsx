"use client";

import { useId, useState } from "react";
import type { RunnerSpec } from "@/lib/course/course-tests";

/**
 * Runs a lesson's compiled code on the learner's input. Inputs change; the code does not.
 * Each course's registry defines the run function and its formatting; a small client wrapper
 * per course passes the spec in (functions cannot be passed from a Server Component).
 */
export function LessonRunner({ runner }: { runner: RunnerSpec }) {
  const baseId = useId();
  const defaults = runner.inputs.map((input) => input.defaultValue);
  const [values, setValues] = useState<string[]>(defaults);
  const [result, setResult] = useState(() => ({ values: defaults, output: runner.run(defaults) }));
  const run = (next: string[]) => setResult({ values: next, output: runner.run(next) });

  return (
    <div className="flex flex-col gap-3 rounded-xl border border-line bg-canvas/40 p-4">
      <p className="text-xs leading-5 text-muted">{runner.intro}</p>
      <form
        className="flex flex-col gap-3 sm:flex-row sm:items-end"
        onSubmit={(event) => {
          event.preventDefault();
          run(values);
        }}
      >
        {runner.inputs.map((input, index) => (
          <div key={input.label} className="flex min-w-0 flex-1 flex-col gap-1.5">
            <label htmlFor={`${baseId}-${index}`} className="text-sm font-medium text-fg">
              {input.label}
            </label>
            <input
              id={`${baseId}-${index}`}
              value={values[index] ?? ""}
              onChange={(event) => setValues((current) => current.map((v, i) => (i === index ? event.target.value : v)))}
              maxLength={120}
              spellCheck={false}
              autoComplete="off"
              className="w-full rounded-lg border border-line bg-canvas px-3 py-2 font-mono text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent"
            />
          </div>
        ))}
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
            key={sample.label}
            type="button"
            onClick={() => {
              setValues([...sample.values]);
              run([...sample.values]);
            }}
            className="rounded-md border border-line px-2 py-0.5 text-xs text-muted hover:bg-canvas hover:text-fg focus-visible:outline-2 focus-visible:outline-accent"
          >
            {sample.label}
          </button>
        ))}
      </div>
      <div aria-live="polite" className="flex flex-col gap-2 border-t border-line pt-3">
        <p className="text-xs text-muted">
          Output for {runner.inputs.map((input, i) => `${input.label} = “${result.values[i] ?? ""}”`).join(", ")}
        </p>
        {result.output.ok ? (
          <dl className="grid gap-x-4 gap-y-1.5 font-mono text-sm sm:grid-cols-[11rem_minmax(0,1fr)]">
            {result.output.rows.map((row, i) => (
              <div key={`${row.label}-${i}`} className="contents">
                <dt className="text-xs text-blue-300">{row.label}</dt>
                <dd className="break-all text-fg">{row.value}</dd>
              </div>
            ))}
          </dl>
        ) : (
          <p className="text-sm text-amber-200">{result.output.message}</p>
        )}
      </div>
    </div>
  );
}
