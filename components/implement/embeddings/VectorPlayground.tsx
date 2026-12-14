"use client";

import { useId, useState } from "react";
import { VECTOR_ERROR_MESSAGES } from "@/lib/embeddings-course/vectors";
import { formatWorking, runVectors } from "@/lib/embeddings-course/runtime";
import { formatCompact, formatTerm, type Magnitude } from "@/lib/embeddings/similarity";

const SAMPLES = [
  { label: "The worked example", a: "1, 3", b: "3, 1" },
  { label: "Perpendicular", a: "2, 0", b: "0, 5" },
  { label: "Opposite", a: "1, 2", b: "-1, -2" },
  { label: "4D", a: "0.1, -0.3, 0.2, 0.05", b: "0.8, 0.1, -0.4, 0.3" },
  { label: "Different dimensions", a: "1, 2, 2", b: "3, 4" },
  { label: "Not a number", a: "1, x", b: "3, 1" },
] as const;

const show = (v: readonly number[]) => `[${v.map(formatCompact).join(", ")}]`;

function MagnitudeWorking({ name, working }: { name: string; working: Magnitude }) {
  return (
    <>
      ‖{name}‖ = √({working.squares.map(formatWorking).join(" + ")}) = √{formatWorking(working.sumOfSquares)} ≈{" "}
      <span className="font-semibold text-blue-300">{formatCompact(working.value)}</span>
    </>
  );
}

/**
 * Runs lesson 1's real functions (createVector, dimension, dotProduct, magnitude) on two
 * vectors the learner types. Inputs change; the code does not.
 */
export function VectorPlayground() {
  const aId = useId();
  const bId = useId();
  const [a, setA] = useState<string>(SAMPLES[0].a);
  const [b, setB] = useState<string>(SAMPLES[0].b);
  const [result, setResult] = useState<{ a: string; b: string; output: ReturnType<typeof runVectors> }>(() => ({
    a: SAMPLES[0].a,
    b: SAMPLES[0].b,
    output: runVectors(SAMPLES[0].a, SAMPLES[0].b),
  }));
  const run = (nextA: string, nextB: string) => setResult({ a: nextA, b: nextB, output: runVectors(nextA, nextB) });
  const report = result.output.ok ? result.output.report : null;

  return (
    <div className="flex flex-col gap-3 rounded-xl border border-line bg-canvas/40 p-4">
      <form
        className="flex flex-col gap-3 sm:flex-row sm:items-end"
        onSubmit={(event) => {
          event.preventDefault();
          run(a, b);
        }}
      >
        {[
          { id: aId, label: "Vector A", value: a, set: setA },
          { id: bId, label: "Vector B", value: b, set: setB },
        ].map((field) => (
          <div key={field.label} className="flex min-w-0 flex-1 flex-col gap-1.5">
            <label htmlFor={field.id} className="text-sm font-medium text-fg">
              {field.label}
            </label>
            <input
              id={field.id}
              value={field.value}
              onChange={(event) => field.set(event.target.value)}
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
      <p className="text-xs text-muted">Numbers separated by commas or spaces, up to 8 components. Brackets are optional.</p>
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-xs text-muted">Try:</span>
        {SAMPLES.map((sample) => (
          <button
            key={sample.label}
            type="button"
            onClick={() => {
              setA(sample.a);
              setB(sample.b);
              run(sample.a, sample.b);
            }}
            className="rounded-md border border-line px-2 py-0.5 text-xs text-muted hover:bg-canvas hover:text-fg focus-visible:outline-2 focus-visible:outline-accent"
          >
            {sample.label}
          </button>
        ))}
      </div>

      <div aria-live="polite" className="flex flex-col gap-2 border-t border-line pt-3">
        <p className="text-xs text-muted">
          Output for A = <span className="font-mono text-fg">{result.a || "(empty)"}</span>, B ={" "}
          <span className="font-mono text-fg">{result.b || "(empty)"}</span>
        </p>
        {!result.output.ok ? (
          <p className="text-sm text-amber-200">
            Vector {result.output.which}: {result.output.detail}
          </p>
        ) : (
          report && (
            <dl className="grid gap-x-4 gap-y-2 font-mono text-sm sm:grid-cols-[9rem_minmax(0,1fr)]">
              <dt className="text-xs text-blue-300">createVector</dt>
              <dd className="break-all text-fg">
                A = {show(report.a)}, B = {show(report.b)}
              </dd>
              <dt className="text-xs text-blue-300">dimension</dt>
              <dd className="text-fg">
                A: {report.dimensionA} · B: {report.dimensionB}
              </dd>
              <dt className="text-xs text-blue-300">magnitude</dt>
              <dd className="flex flex-col gap-0.5 break-all text-fg">
                <span>
                  <MagnitudeWorking name="A" working={report.workingA} />
                </span>
                <span>
                  <MagnitudeWorking name="B" working={report.workingB} />
                </span>
              </dd>
              <dt className="text-xs text-blue-300">dotProduct</dt>
              <dd className="break-all text-fg">
                {report.dot ? (
                  <span className="flex flex-col gap-0.5">
                    <span>
                      {report.dot.terms.map((t) => `${formatTerm(t.a)} × ${formatTerm(t.b)}`).join(" + ")}
                    </span>
                    <span>
                      = {report.dot.terms.map((t) => (t.product < 0 ? `(${formatWorking(t.product)})` : formatWorking(t.product))).join(" + ")} ={" "}
                      <span className="font-semibold text-blue-300">{formatWorking(report.dot.value)}</span>
                    </span>
                    <span className="font-sans text-xs leading-5 text-muted">{report.dot.meaning}</span>
                  </span>
                ) : (
                  <span className="font-sans text-amber-200">
                    VectorError: {report.dotProblem ? VECTOR_ERROR_MESSAGES[report.dotProblem] : "not computed"}
                  </span>
                )}
              </dd>
            </dl>
          )
        )}
      </div>
    </div>
  );
}
