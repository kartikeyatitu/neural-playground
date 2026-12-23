"use client";

import { useId } from "react";
import { CALCULATION_EXAMPLES, RESPONSES, VOTE_SCENARIOS } from "@/content/prompt-engineering/reasoning-chaining-presets";
import { ACADEMY_FIELDS, formatAmount } from "@/lib/prompting/academy";
import { MAX_EXPRESSION_LENGTH, MAX_NESTING, extractFinalAnswer, normalizeAnswer, type ReasoningMode } from "@/lib/prompting/reasoning";
import { FAILURE_TEXT, REASONING_PARTS, deriveReasoningView, type ReasoningAction, type ReasoningPart, type ReasoningState } from "@/lib/prompting/reasoning-state";
import { Choice, Computed, HandWritten, ItemControls, LiveRegion, Panel, PartNav, PromptPreview, buttonClass, fieldClass, useFocusAfterChange } from "./ui";

type View = ReturnType<typeof deriveReasoningView>;
type Props = { state: ReasoningState; dispatch: (a: ReasoningAction) => void; view: View };

const MODES: readonly { id: ReasoningMode; label: string; adds: string }[] = [
  { id: "direct", label: "Direct answer", adds: "Only the answer line. Shortest prompt and output; nothing to check except the final number." },
  { id: "zero-shot-cot", label: "Zero-shot CoT", adds: "Asks for each calculation as “expression = result” before the answer, with no example. The format is described, not shown." },
  { id: "few-shot-cot", label: "Few-shot CoT", adds: "The same request plus a worked example from a different club, so the format is demonstrated. Longer on every request." },
  { id: "structured", label: "Structured working", adds: "Asks for the input values first, then calculations using only + - × / and brackets, which the arithmetic checker in G4 can read." },
  { id: "verify-steps", label: "Verification instruction", adds: "Asks the model to recalculate its lines before answering. That recheck is more generated text, not verification: G4 shows a check run by code." },
];

const money = (n: number) => formatAmount(n);

// ── G1. Prompt comparison ───────────────────────────────────────────────────

function PromptsPart({ state, dispatch, view }: Props) {
  const name = useId();
  const mode = MODES.find((m) => m.id === state.mode) ?? MODES[0];
  if (!view.question) return <InvalidInputs view={view} />;
  return (
    <div className="flex flex-col gap-4">
      <Choice legend="Reasoning guidance" name={name} value={state.mode} options={MODES} onChange={(mode) => dispatch({ type: "mode", mode })} />
      <p className="rounded-xl bg-surface px-4 py-3 text-sm leading-6 text-fg">
        <span className="font-medium">{mode?.label}: </span>
        {mode?.adds}
      </p>
      <div className="grid gap-4 lg:grid-cols-2 lg:items-start">
        <PromptPreview label={`${mode?.label ?? ""} prompt`} text={view.prompt} stats={view.promptStats} tone="border-accent/60" />
        <div className="flex flex-col gap-2">
          <PromptPreview label="Direct prompt, for comparison" text={view.direct} stats={view.directStats} />
          <p className="text-xs leading-5 text-muted">
            {view.promptStats.characters - view.directStats.characters >= 0 ? "+" : ""}
            {view.promptStats.characters - view.directStats.characters} characters (code points, not tokens) compared with the direct prompt, on every request. Built by <code className="font-mono">buildReasoningPrompt</code> from the
            inputs in G2. All modes end with an “Answer:” line so code can extract the answer.
          </p>
        </div>
      </div>
    </div>
  );
}

function InvalidInputs({ view }: { view: View }) {
  return (
    <p role="alert" className="rounded-xl border border-rose-400/60 bg-rose-400/5 px-4 py-3 text-sm text-fg">
      The academy inputs are not valid ({view.errors.map((e) => e.message).join(" ")}). Fix them in{" "}
      <a href="#reasoning.calculation" className="text-blue-300 underline focus-visible:outline-2 focus-visible:outline-accent">
        G2 · Calculation
      </a>
      .
    </p>
  );
}

// ── G2. Sports academy calculation ──────────────────────────────────────────

function CalculationPart({ state, dispatch, view }: Props) {
  const base = useId();
  const sample = extractFinalAnswer(RESPONSES.correct);
  const sampleAnswer = sample.ok ? normalizeAnswer(sample.answer) : null;
  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] lg:items-start">
      <Panel title="Inputs (per month)">
        {ACADEMY_FIELDS.map((f) => {
          const error = view.errors.find((e) => e.field === f.id);
          const id = `${base}-${f.id}`;
          return (
            <div key={f.id} className="flex flex-col gap-1">
              <label htmlFor={id} className="text-xs text-muted">
                {f.label}
              </label>
              <input
                id={id}
                inputMode={f.whole ? "numeric" : "decimal"}
                value={state.draft[f.id]}
                onChange={(e) => dispatch({ type: "input", field: f.id, text: e.target.value })}
                aria-invalid={error ? true : undefined}
                aria-describedby={error ? `${id}-error` : undefined}
                className={`${fieldClass} font-mono ${error ? "border-rose-400" : ""}`}
              />
              {error && (
                <p id={`${id}-error`} className="text-xs text-rose-300">
                  {error.message}
                </p>
              )}
            </div>
          );
        })}
        <button type="button" onClick={() => dispatch({ type: "resetInputs" })} className={`${buttonClass} self-start`}>
          Reset inputs
        </button>
      </Panel>
      <div className="flex flex-col gap-4">
        <Panel title="Independent result">
          <Computed />
          {view.finances ? (
            <ol className="flex flex-col gap-2" aria-label="Calculation steps">
              {view.finances.steps.map((step, i) => (
                <li key={step.id} className="flex flex-col gap-1">
                  {i > 0 && (
                    <span aria-hidden="true" className="pl-4 text-muted">
                      ↓
                    </span>
                  )}
                  <div className={`flex flex-wrap items-baseline justify-between gap-2 rounded-lg border-l-4 bg-canvas/60 px-3 py-2 ${step.id === "annual" ? "border-emerald-400" : "border-sky-400"}`}>
                    <span className="text-sm text-muted">{step.label}</span>
                    <span className="font-mono text-sm text-fg">
                      {step.expression} = <span className="font-semibold">{money(step.value)}</span>
                    </span>
                  </div>
                </li>
              ))}
            </ol>
          ) : (
            <p className="text-sm text-rose-300">No result until every input is valid.</p>
          )}
          <p className="text-xs leading-5 text-muted">Computed in whole cents, so decimal fees never drift. This is plain arithmetic in TypeScript; no model is involved.</p>
        </Panel>
        <Panel title="An illustrative model response">
          <HandWritten />
          <pre className="rounded-lg bg-canvas p-3 font-mono text-[12.5px] leading-5 whitespace-pre-wrap text-fg">{RESPONSES.correct}</pre>
          <p className="text-sm text-fg" role="status">
            {view.expected === null
              ? "Nothing to compare until the inputs are valid."
              : sampleAnswer === view.expected
                ? `Its answer (${sampleAnswer}) matches the computed annual profit.`
                : `Its answer (${sampleAnswer ?? "none"}) does not match the computed annual profit (${view.expected}). It was written for the default inputs; the code recomputes whenever you edit them.`}
          </p>
        </Panel>
      </div>
    </div>
  );
}

// ── G3. Self-consistency ────────────────────────────────────────────────────

function verdictText(view: View): { text: string; tone: string } {
  const v = view.vote.verdict;
  const of = `of ${view.vote.total} responses`;
  switch (v.kind) {
    case "strict-majority":
      return { text: `Strict majority: ${v.answer} (${v.count} ${of}, more than half).`, tone: "border-emerald-400 bg-emerald-400/10" };
    case "plurality":
      return { text: `Plurality only: ${v.answer} leads with ${v.count} ${of}, which is not more than half. Treat it as weak.`, tone: "border-amber-400 bg-amber-400/5" };
    case "tie":
      return { text: `Tie: ${v.answers.join(" and ")} with ${v.count} each. No answer is chosen; the application must decide what to do, for example sample again or escalate.`, tone: "border-amber-400 bg-amber-400/5" };
    case "no-valid-answers":
      return { text: `No valid answers: none of the ${view.vote.total} responses has exactly one “Answer:” line.`, tone: "border-rose-400 bg-rose-400/5" };
  }
}

function VotesPart({ state, dispatch, view }: Props) {
  const focus = useFocusAfterChange();
  const verdict = verdictText(view);
  const max = Math.max(1, ...view.vote.tallies.map((t) => t.count));
  const move = (id: string, direction: -1 | 1) => {
    focus.request(`${id}:${direction === -1 ? "up" : "down"}`, `${id}:${direction === -1 ? "down" : "up"}`);
    dispatch({ type: "moveCandidate", id, direction });
  };
  const remove = (index: number) => {
    const neighbour = state.candidates[index + 1] ?? state.candidates[index - 1];
    focus.request(neighbour ? `${neighbour.id}:text` : "add");
    const item = state.candidates[index];
    if (item) dispatch({ type: "removeCandidate", id: item.id });
  };
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Load a set of responses">
        <span className="text-xs text-muted">Load:</span>
        {VOTE_SCENARIOS.map((s) => (
          <button key={s.id} type="button" onClick={() => dispatch({ type: "loadScenario", id: s.id })} className={buttonClass}>
            {s.label}
          </button>
        ))}
      </div>
      <div className="grid gap-4 lg:grid-cols-2 lg:items-start">
        <Panel title="Sampled responses (hand-written, editable)">
          <HandWritten>Each stands in for one sampled response to the same prompt</HandWritten>
          <ol className="flex flex-col gap-2" aria-label="Responses">
            {state.candidates.map((c, index) => {
              const cv = view.candidates[index];
              return (
                <li key={c.id} className="flex flex-col gap-2 rounded-xl border-l-4 border-violet-400 bg-canvas/40 p-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-medium text-fg">Response {index + 1}</span>
                    <ItemControls noun="response" index={index} count={state.candidates.length} id={c.id} focus={focus} onMove={(d) => move(c.id, d)} onRemove={() => remove(index)} />
                  </div>
                  <label className="sr-only" htmlFor={`${c.id}-text`}>
                    Response {index + 1} text
                  </label>
                  <textarea id={`${c.id}-text`} ref={focus.register(`${c.id}:text`)} value={c.text} onChange={(e) => dispatch({ type: "editCandidate", id: c.id, text: e.target.value })} className={`${fieldClass} font-mono text-[12.5px]`} />
                  {cv && (
                    <p className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted">
                      <span>
                        Extracted: {cv.answer === null ? <span className="text-rose-300">none ({cv.failure})</span> : <span className="font-mono text-fg">{cv.answer}</span>}
                      </span>
                      <span>
                        Arithmetic: {cv.calculations.correct} correct, {cv.calculations.wrong} wrong{cv.calculations.unreadable > 0 ? `, ${cv.calculations.unreadable} unreadable` : ""}
                      </span>
                      <span>
                        Computed value: {cv.matchesComputed === null ? "not compared" : cv.matchesComputed ? <span className="text-emerald-300">✓ matches</span> : <span className="text-rose-300">✗ differs</span>}
                      </span>
                    </p>
                  )}
                </li>
              );
            })}
          </ol>
          <button type="button" ref={focus.register("add")} onClick={() => { focus.request(`r${state.nextId}:text`); dispatch({ type: "addCandidate" }); }} className={`${buttonClass} self-start`}>
            Add response
          </button>
        </Panel>
        <Panel title="Vote">
          <Computed>Extraction and counting by code</Computed>
          {view.vote.tallies.length > 0 && (
            <dl className="flex flex-col gap-1.5">
              {view.vote.tallies.map((t) => (
                <div key={t.answer} className="grid grid-cols-[5rem_minmax(0,1fr)_4rem] items-center gap-2">
                  <dt className="truncate font-mono text-xs text-fg">{t.answer}</dt>
                  <dd className="h-3 rounded-sm bg-canvas" aria-hidden="true">
                    <div className={`h-3 rounded-sm ${t.answer === view.expected ? "bg-emerald-400/80" : "bg-sky-400/80"}`} style={{ width: `${(t.count / max) * 100}%` }} />
                  </dd>
                  <dd className="text-right font-mono text-xs text-muted">
                    {t.count} of {view.vote.total}
                  </dd>
                </div>
              ))}
            </dl>
          )}
          {view.vote.invalid.length > 0 && (
            <p className="text-xs text-muted">
              Invalid ({view.vote.invalid.length}, counted against a majority): {view.vote.invalid.map((i) => `response ${i.sample + 1}, ${FAILURE_TEXT[i.reason]}`).join("; ")}.
            </p>
          )}
          <p role="status" className={`rounded-lg border-l-4 px-3 py-2 text-sm text-fg ${verdict.tone}`}>
            {verdict.text}
          </p>
          {view.vote.total > 0 && (
            <p className="text-sm text-muted">
              Agreement: <span className="font-mono text-fg">{Math.round(view.agreement * 100)}%</span> of these responses give the most common answer. This describes these samples only; it is not a
              calibrated confidence that the answer is right.
            </p>
          )}
          {view.expected !== null && (
            <p className={`rounded-lg px-3 py-2 text-sm ${view.leaderMatchesComputed === false ? "bg-rose-400/10 text-rose-200" : "bg-canvas text-muted"}`}>
              Independent check: code computes <span className="font-mono text-fg">{view.expected}</span>.{" "}
              {view.leaderMatchesComputed === null
                ? "There is no single leading answer to compare."
                : view.leaderMatchesComputed
                  ? "The leading answer matches."
                  : "The leading answer is wrong: several responses can agree on the same mistake, and voting cannot detect it."}
            </p>
          )}
        </Panel>
      </div>
    </div>
  );
}

// ── G4. Arithmetic verification ─────────────────────────────────────────────

const STATUS = {
  correct: { mark: "✓ correct", tone: "border-emerald-400 bg-emerald-400/5" },
  wrong: { mark: "✗ wrong", tone: "border-rose-400 bg-rose-400/10" },
  unreadable: { mark: "? unreadable", tone: "border-amber-400 bg-amber-400/5" },
} as const;

function ArithmeticPart({ state, dispatch, view }: Props) {
  const id = useId();
  const { checks, answer, failure } = view.working;
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Load an example">
        <span className="text-xs text-muted">Load:</span>
        {CALCULATION_EXAMPLES.map((e) => (
          <button key={e.id} type="button" onClick={() => dispatch({ type: "loadWorking", id: e.id })} className={buttonClass}>
            {e.label}
          </button>
        ))}
      </div>
      <div className="grid gap-4 lg:grid-cols-2 lg:items-start">
        <Panel title="Working to check (hand-written, editable)">
          <HandWritten />
          <label htmlFor={id} className="sr-only">
            Working to check
          </label>
          <textarea id={id} value={state.working} onChange={(e) => dispatch({ type: "working", text: e.target.value })} className={`${fieldClass} min-h-40 font-mono text-[12.5px]`} />
          <p className="text-xs leading-5 text-muted">Lines of the form “… expression = number” are checked. Use numbers, + - × * / ÷ and brackets.</p>
        </Panel>
        <Panel title="Recomputed line by line">
          <Computed>Recomputed by a restricted parser (no eval)</Computed>
          {checks.length === 0 ? (
            <p className="text-sm text-muted">No calculation lines found.</p>
          ) : (
            <ol className="flex flex-col gap-1.5" aria-label="Calculation checks">
              {checks.map((c) => (
                <li key={c.line} className={`flex flex-col gap-0.5 rounded-lg border-l-4 px-3 py-1.5 ${STATUS[c.status].tone}`}>
                  <span className="text-xs text-muted">
                    Line {c.line}: <span className="font-semibold text-fg">{STATUS[c.status].mark}</span>
                  </span>
                  <code className="font-mono text-[13px] break-words text-fg">
                    {c.expression} = {c.claimed}
                  </code>
                  <span className="text-xs text-muted">{c.status === "unreadable" ? c.error : c.status === "wrong" ? `Code computes ${money(c.computed ?? 0)}.` : `Code computes ${money(c.computed ?? 0)} as well.`}</span>
                </li>
              ))}
            </ol>
          )}
          <p role="status" className="rounded-lg bg-canvas px-3 py-2 text-sm text-fg">
            Final answer: {answer === null ? `none (${failure})` : <span className="font-mono">{answer}</span>}.{" "}
            {view.expected === null
              ? "No independent value: the inputs in G2 are invalid."
              : answer === null
                ? ""
                : answer === view.expected
                  ? `Matches the value computed from the G2 inputs (${view.expected}).`
                  : `Differs from the value computed from the G2 inputs (${view.expected})${checks.length > 0 && checks.every((c) => c.status === "correct") ? ", even though every line's arithmetic is correct: a source value or a step is wrong" : ""}.`}
          </p>
        </Panel>
      </div>
      <Panel title="What this check cannot do">
        <ul className="list-disc pl-5 text-sm leading-6 text-muted">
          <li>It checks arithmetic, not inputs: “48 × 110 = 5280” is correct arithmetic on a wrong fee. Only comparing with values computed from the source data catches that.</li>
          <li>It checks only lines written as “expression = number”. Prose such as “roughly eleven thousand” is not checked.</li>
          <li>It does not check that the right operation was used, for example monthly instead of annual profit.</li>
          <li>
            Unsupported: exponents (1e3, ^), percentages, units, functions and variables. Expressions are limited to {MAX_EXPRESSION_LENGTH} characters and {MAX_NESTING} levels of nesting.
          </li>
          <li>Numbers are compared after rounding to two decimals, the precision of money.</li>
        </ul>
      </Panel>
    </div>
  );
}

// ── Explorer G ──────────────────────────────────────────────────────────────

export function ReasoningExplorer({ state, dispatch, part }: { state: ReasoningState; dispatch: (a: ReasoningAction) => void; part: ReasoningPart }) {
  const view = deriveReasoningView(state);
  const props = { state, dispatch, view };
  return (
    <div className="flex flex-col gap-4">
      <LiveRegion text={state.announcement} />
      <PartNav explorer="reasoning" parts={REASONING_PARTS} current={part} label="Reasoning explorer parts" />
      <p className="rounded-xl border border-amber-400/50 bg-amber-400/5 px-4 py-3 text-sm leading-6 text-fg">
        No model is called. Responses marked <em>hand-written</em> stand in for model outputs; values marked <em>computed</em> come from TypeScript running in your browser.
      </p>
      {part === "prompts" && <PromptsPart {...props} />}
      {part === "calculation" && <CalculationPart {...props} />}
      {part === "votes" && <VotesPart {...props} />}
      {part === "arithmetic" && <ArithmeticPart {...props} />}
    </div>
  );
}
