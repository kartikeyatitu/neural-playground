"use client";

import { useId, type ReactNode } from "react";
import { REFINE_DURATIONS, REFINE_SCENARIOS } from "@/content/prompt-engineering/reasoning-chaining-presets";
import { MAX_REFINE_ATTEMPTS } from "@/lib/prompting/chain-plan";
import {
  CHAINING_PARTS,
  WORKFLOWS,
  deriveLatencyView,
  deriveRefinementView,
  deriveRoutingView,
  deriveWorkflowView,
  type ChainingAction,
  type ChainingPart,
  type ChainingState,
} from "@/lib/prompting/chaining-state";
import { textStats } from "@/lib/prompting/prompt-builder";
import { Choice, Computed, HandWritten, IssueList, ItemControls, LiveRegion, Panel, PartNav, PromptPreview, buttonClass, fieldClass, useFocusAfterChange } from "./ui";
import { WorkflowDiagram, WorkflowTimeline } from "./WorkflowSvg";

type Props = { state: ChainingState; dispatch: (a: ChainingAction) => void };

const range = (r: { min: number; max: number }, unit = "") => (r.min === r.max ? `${r.min}${unit}` : `${r.min}–${r.max}${unit}`);

function KindBadge({ kind }: { kind: "model" | "code" }) {
  return kind === "model" ? (
    <span className="rounded border border-violet-400/70 px-1.5 py-0.5 text-[11px] text-violet-300">model call</span>
  ) : (
    <span className="rounded border border-dashed border-emerald-400/70 px-1.5 py-0.5 text-[11px] text-emerald-300">application code</span>
  );
}

function Field({ term, children }: { term: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <dt className="text-xs font-medium text-muted">{term}</dt>
      <dd className="text-sm leading-6 text-fg">{children}</dd>
    </div>
  );
}

// ── H1. Workflow ────────────────────────────────────────────────────────────

function WorkflowPart({ state, dispatch }: Props) {
  const view = deriveWorkflowView(state);
  const name = useId();
  const s = view.selected;
  const outputId = useId();
  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] lg:items-start">
      <Panel title="SQL workflow: plan, generate, review, validate">
        <WorkflowDiagram title="SQL workflow" stages={view.stages} levels={view.levels} selected={state.selectedStage} onSelect={(id) => dispatch({ type: "selectStage", id })} />
        <p className="text-xs leading-5 text-muted">Solid violet: a model call. Dashed green: application code. Arrows point from a stage to the stages that need its output.</p>
        <Choice legend="Inspect a stage" name={name} value={state.selectedStage} options={view.details.map((d) => ({ id: d.id, label: d.label }))} onChange={(id) => dispatch({ type: "selectStage", id })} />
      </Panel>
      {s && (
        <Panel title={`Stage: ${s.label}`}>
          <div className="flex flex-wrap items-center gap-2">
            <KindBadge kind={s.kind} />
            <span className="text-xs text-muted">Depends on: {s.dependsOn.length === 0 ? "nothing (first stage)" : s.dependsOn.map((d) => view.details.find((x) => x.id === d)?.label ?? d).join(", ")}</span>
          </div>
          <dl className="flex flex-col gap-3">
            <Field term="Input">{s.input}</Field>
            <Field term="Constructed prompt">
              {s.prompt === null ? <span className="text-muted">None: this stage is application code, not a model call.</span> : <PromptPreview label={`${s.label} prompt`} text={s.prompt} stats={textStats(s.prompt)} />}
            </Field>
            <Field term="Output">
              {s.id === "validate" ? (
                <span className="flex flex-col gap-1">
                  <Computed>Result of validateReadOnlySql on the Generator’s output</Computed>
                  <span role="status" className={s.check?.valid ? "text-emerald-300" : "text-rose-300"}>
                    {s.check?.valid ? "✓ Valid: the query may run." : `✗ Rejected: ${s.check?.errors.join(" ")}`}
                  </span>
                </span>
              ) : s.id === "generate" ? (
                <span className="flex flex-col gap-1">
                  <HandWritten>Hand-written illustration; edit it to test the Validator</HandWritten>
                  <label htmlFor={outputId} className="sr-only">
                    Generator output
                  </label>
                  <textarea id={outputId} value={state.generatorOutput} onChange={(e) => dispatch({ type: "generatorOutput", text: e.target.value })} className={`${fieldClass} font-mono text-[12.5px]`} />
                </span>
              ) : (
                <span className="flex flex-col gap-1">
                  <HandWritten />
                  <pre className="rounded-lg bg-canvas p-2 font-mono text-[12.5px] whitespace-pre-wrap">{s.output}</pre>
                </span>
              )}
            </Field>
            <Field term="Validation requirement">
              {s.validation}
              {s.check && s.id !== "validate" && (
                <span className={`mt-1 block text-xs ${s.check.valid ? "text-emerald-300" : "text-rose-300"}`}>
                  Checked by code on the output above: {s.check.valid ? "✓ passes" : `✗ ${s.check.errors.join(" ")}`}
                </span>
              )}
            </Field>
            <Field term="Failure condition">{s.failure}</Field>
          </dl>
        </Panel>
      )}
    </div>
  );
}

// ── H2. Latency ─────────────────────────────────────────────────────────────

function LatencyPart({ state, dispatch }: Props) {
  const view = deriveLatencyView(state);
  const routing = deriveRoutingView(state);
  const refine = deriveRefinementView(state);
  const name = useId();
  const base = useId();
  const sched = view.schedule;
  return (
    <div className="flex flex-col gap-4">
      <p className="rounded-xl border border-amber-400/50 bg-amber-400/5 px-4 py-3 text-sm leading-6 text-fg">
        All durations are <strong>hypothetical</strong>: numbers you type to explore the arithmetic, not measurements of any model, provider or network.
      </p>
      <Choice legend="Workflow" name={name} value={state.workflowId} options={WORKFLOWS.map((w) => ({ id: w.id, label: w.label }))} onChange={(id) => dispatch({ type: "workflow", id })} />
      <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] lg:items-start">
        <Panel title="Hypothetical durations (ms)">
          {view.texts.map((t) => {
            const id = `${base}-${t.id}`;
            const bad = view.issues.some((i) => i.stageId === t.id);
            return (
              <div key={t.id} className="grid grid-cols-[minmax(0,1fr)_7rem] items-center gap-2">
                <label htmlFor={id} className="flex flex-wrap items-center gap-1.5 text-sm text-fg">
                  {t.label} <KindBadge kind={t.kind} />
                </label>
                <input id={id} inputMode="numeric" value={t.text} aria-invalid={bad ? true : undefined} onChange={(e) => dispatch({ type: "duration", id: t.id, text: e.target.value })} className={`${fieldClass} font-mono ${bad ? "border-rose-400" : ""}`} />
              </div>
            );
          })}
          <button type="button" onClick={() => dispatch({ type: "resetDurations" })} className={`${buttonClass} self-start`}>
            Reset durations
          </button>
          {view.issues.length > 0 && <IssueList issues={view.issues.map((i) => ({ severity: "error" as const, message: i.message }))} label="Duration problems" />}
          <WorkflowDiagram title={`${view.workflow?.label ?? ""} dependencies`} stages={view.stages} levels={view.levels} />
        </Panel>
        <Panel title="Results">
          <Computed>Computed from the dependencies and your durations</Computed>
          {sched ? (
            <>
              <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                <Field term="One at a time">{sched.sequentialMs} ms</Field>
                <Field term="Independent stages together">{sched.parallelMs} ms</Field>
                <Field term="Saved">{sched.sequentialMs - sched.parallelMs} ms</Field>
                <Field term="Model calls">{sched.modelCalls} (the same either way)</Field>
                <Field term="Code stages">{sched.codeStages}</Field>
                <Field term="Longest chain">{sched.criticalPath.map((id) => view.stages.find((s) => s.id === id)?.label ?? id).join(" → ")}</Field>
              </dl>
              <WorkflowTimeline stages={view.stages} schedule={sched} />
              <p className="text-xs leading-5 text-muted">
                Only stages whose inputs are ready can overlap: a stage starts when the last stage it depends on ends. Running in parallel saves time but never saves calls. Shortening a stage off the
                longest chain does not shorten the total.
              </p>
            </>
          ) : (
            <p className="text-sm text-rose-300">Fix the durations to see the timelines.</p>
          )}
          <h5 className="pt-2 text-sm font-medium text-fg">Where the number of calls varies</h5>
          <table className="w-full text-left text-sm">
            <thead className="text-xs text-muted">
              <tr>
                <th className="py-1 font-medium">Pattern</th>
                <th className="py-1 font-medium">Model calls (best–worst)</th>
                <th className="py-1 font-medium">Hypothetical time</th>
              </tr>
            </thead>
            <tbody className="text-fg">
              <tr className="border-t border-line">
                <td className="py-1">Routing (H3, {routing.labels.length} branches)</td>
                <td className="py-1 font-mono">{range(routing.calls)}</td>
                <td className="py-1 font-mono">{range(routing.latency, " ms")}</td>
              </tr>
              <tr className="border-t border-line">
                <td className="py-1">Refinement (H4, up to {state.maxAttempts} attempts)</td>
                <td className="py-1 font-mono">{range(refine.calls)}</td>
                <td className="py-1 font-mono">{range(refine.latency, " ms")}</td>
              </tr>
            </tbody>
          </table>
        </Panel>
      </div>
    </div>
  );
}

// ── H3. Routing ─────────────────────────────────────────────────────────────

function RoutingPart({ state, dispatch }: Props) {
  const view = deriveRoutingView(state);
  const focus = useFocusAfterChange();
  const name = useId();
  const ticketId = useId();
  const chosen = view.decision.source === "rule" ? view.decision.label : null;
  const move = (id: string, direction: -1 | 1) => {
    focus.request(`${id}:${direction === -1 ? "up" : "down"}`, `${id}:${direction === -1 ? "down" : "up"}`);
    dispatch({ type: "moveRule", id, direction });
  };
  const remove = (index: number) => {
    const neighbour = state.rules[index + 1] ?? state.rules[index - 1];
    focus.request(neighbour ? `${neighbour.id}:up` : "reset", neighbour ? `${neighbour.id}:down` : undefined);
    const rule = state.rules[index];
    if (rule) dispatch({ type: "removeRule", id: rule.id });
  };
  return (
    <div className="flex flex-col gap-4">
      <div className="grid gap-4 lg:grid-cols-2 lg:items-start">
        <Panel title="Ticket and rules">
          <label htmlFor={ticketId} className="text-xs text-muted">
            Ticket text
          </label>
          <textarea id={ticketId} value={state.ticket} onChange={(e) => dispatch({ type: "ticket", text: e.target.value })} className={fieldClass} />
          <ol className="flex flex-col gap-1.5" aria-label="Rules, in evaluation order">
            {state.rules.map((rule, index) => (
              <li key={rule.id} className={`flex flex-col gap-1.5 rounded-lg border-l-4 px-3 py-2 ${view.decision.source === "rule" && view.decision.ruleId === rule.id ? "border-emerald-400 bg-emerald-400/10" : "border-sky-400 bg-canvas/40"}`}>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-medium text-fg">Rule {index + 1}</span>
                  <ItemControls noun="rule" index={index} count={state.rules.length} id={rule.id} focus={focus} onMove={(d) => move(rule.id, d)} onRemove={() => remove(index)} />
                </div>
                <span className="text-sm break-words text-fg">
                  If it mentions {rule.condition.kind === "containsAny" ? "any" : "all"} of {rule.condition.terms.map((t) => `“${t}”`).join(", ")} → <span className="font-mono">{rule.label}</span>
                </span>
              </li>
            ))}
          </ol>
          <p className="text-sm text-muted">
            Otherwise → <span className="font-mono text-fg">other</span> (fallback)
          </p>
          <div className="flex flex-wrap gap-2">
            <button type="button" onClick={() => dispatch({ type: "addShadowedRule" })} className={buttonClass}>
              Add rule “password reset email” → bug
            </button>
            <button type="button" ref={focus.register("reset")} onClick={() => dispatch({ type: "resetRules" })} className={buttonClass}>
              Reset rules
            </button>
          </div>
          <IssueList issues={view.issues} label="Rule checks" />
        </Panel>
        <Panel title="Route">
          <Choice
            legend="Who decides the route"
            name={name}
            value={state.router}
            options={[
              { id: "code", label: "Code (evaluateRules)" },
              { id: "model", label: "A classifier model call" },
            ]}
            onChange={(router) => dispatch({ type: "router", router })}
          />
          <ol className="flex flex-col items-stretch gap-1 text-sm" aria-label="Routing path">
            <li className="rounded-lg border border-line bg-canvas/40 px-3 py-1.5 text-fg">Ticket</li>
            <li aria-hidden="true" className="pl-4 text-muted">
              ↓
            </li>
            <li className={`rounded-lg border-2 px-3 py-1.5 ${state.router === "code" ? "border-dashed border-emerald-400" : "border-violet-400"}`}>
              <span className="text-fg">{state.router === "code" ? "Router: application code" : "Router: classifier call"}</span> <KindBadge kind={state.router === "code" ? "code" : "model"} />
            </li>
            <li aria-hidden="true" className="pl-4 text-muted">
              ↓
            </li>
            <li>
              <ul className="grid gap-1.5 sm:grid-cols-2" aria-label="Branches">
                {[...view.labels, "fallback"].map((label) => {
                  const active = label === "fallback" ? chosen === null : chosen === label;
                  return (
                    <li key={label} aria-current={active ? "true" : undefined} className={`rounded-lg border px-3 py-1.5 ${active ? "border-emerald-400 bg-emerald-400/15 text-fg" : "border-line text-muted"}`}>
                      {active && <span aria-hidden="true">● </span>}
                      {label === "fallback" ? "Fallback: hand to staff (no call)" : `${label}: draft reply (model call)`}
                    </li>
                  );
                })}
              </ul>
            </li>
          </ol>
          <p role="status" className="rounded-lg bg-canvas px-3 py-2 text-sm text-fg">
            {view.decision.source === "rule"
              ? `Code chooses ${view.decision.label}: rule ${state.rules.findIndex((r) => r.id === (view.decision.source === "rule" ? view.decision.ruleId : "")) + 1} matched “${view.decision.matchedTerms.join("”, “")}”.`
              : "No rule matched: the fallback applies."}{" "}
            Model calls for this ticket: {view.thisTicketCalls}. For any ticket: {range(view.calls)} (hypothetical time {range(view.latency, " ms")}).
          </p>
          {state.router === "model" ? (
            <>
              <PromptPreview label="Classifier prompt" text={view.classifierPrompt} stats={textStats(view.classifierPrompt)} />
              <p className="text-xs leading-5 text-muted">
                A model would read these rules and reply with a label. Its reply is not simulated here: the highlighted branch is what code decides, which a model usually but not always matches. A
                model can handle paraphrases (“unable to sign in”) that keyword rules miss, at the cost of one more call.
              </p>
            </>
          ) : (
            <p className="text-xs leading-5 text-muted">Deterministic: the same ticket and rule order always give the same branch, it costs no call, and it can be unit-tested. It only sees the listed terms.</p>
          )}
        </Panel>
      </div>
    </div>
  );
}

// ── H4. Refinement ──────────────────────────────────────────────────────────

function RefinementPart({ state, dispatch }: Props) {
  const view = deriveRefinementView(state);
  const name = useId();
  const limitId = useId();
  const outcome = view.trace.outcome;
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-end gap-4">
        <Choice legend="Scenario" name={name} value={state.refineScenario} options={REFINE_SCENARIOS.map((s) => ({ id: s.id, label: s.label }))} onChange={(id) => dispatch({ type: "refineScenario", id })} />
        <label htmlFor={limitId} className="flex flex-col gap-1 text-xs text-muted">
          maxAttempts (total, first included)
          <select id={limitId} value={state.maxAttempts} onChange={(e) => dispatch({ type: "maxAttempts", value: Number(e.target.value) })} className="rounded-md border border-line bg-canvas px-2 py-1.5 text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent">
            {Array.from({ length: MAX_REFINE_ATTEMPTS }, (_, i) => i + 1).map((n) => (
              <option key={n} value={n}>
                {n} {n === 1 ? "(no retries)" : `(1 + up to ${n - 1} ${n === 2 ? "retry" : "retries"})`}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] lg:items-start">
        <Panel title="The loop">
          <svg viewBox="0 0 360 200" role="img" aria-label="Bounded refinement loop" className="mx-auto w-full max-w-sm">
            <desc>
              Generate SQL (model call), critique it (model call), validate it (application code). If valid, accept. If not and fewer than {state.maxAttempts} attempts have been made, retry with the errors.
              Otherwise stop and report failure.
            </desc>
            <defs>
              <marker id="refine-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                <path d="M0 0 10 5 0 10z" className="fill-muted" />
              </marker>
            </defs>
            {[
              { x: 8, label: "Generate", sub: "model call", model: true },
              { x: 128, label: "Critique", sub: "model call", model: true },
              { x: 248, label: "Validate", sub: "app code", model: false },
            ].map((b) => (
              <g key={b.label}>
                <rect x={b.x} y="20" width="104" height="44" rx="9" strokeWidth="1.5" strokeDasharray={b.model ? undefined : "5 3"} className={`fill-canvas ${b.model ? "stroke-violet-400" : "stroke-emerald-400"}`} />
                <text x={b.x + 52} y="39" textAnchor="middle" className="fill-fg text-[12px] font-medium">
                  {b.label}
                </text>
                <text x={b.x + 52} y="55" textAnchor="middle" className={`text-[11px] ${b.model ? "fill-violet-300" : "fill-emerald-300"}`}>
                  {b.sub}
                </text>
              </g>
            ))}
            <line x1="113" y1="42" x2="126" y2="42" stroke="currentColor" className="text-muted" markerEnd="url(#refine-arrow)" />
            <line x1="233" y1="42" x2="246" y2="42" stroke="currentColor" className="text-muted" markerEnd="url(#refine-arrow)" />
            <path d="M314 66 V96" stroke="currentColor" className="text-muted" markerEnd="url(#refine-arrow)" />
            <rect x="268" y="100" width="88" height="30" rx="8" strokeWidth={outcome === "accepted" ? 3 : 1.5} className="fill-canvas stroke-emerald-400" />
            <text x="312" y="120" textAnchor="middle" className="fill-emerald-300 text-[12px]">
              pass: accept
            </text>
            <path d="M256 64 C250 160 60 160 60 68" fill="none" stroke="currentColor" strokeDasharray="5 3" className="text-rose-400" markerEnd="url(#refine-arrow)" />
            <text x="150" y="152" textAnchor="middle" className="fill-rose-300 text-[11.5px]">
              fail: retry with the errors
            </text>
            <rect x="80" y="166" width="200" height="28" rx="8" strokeWidth={outcome === "exhausted" ? 3 : 1.5} className="fill-canvas stroke-rose-400" />
            <text x="180" y="185" textAnchor="middle" className="fill-rose-300 text-[11.5px]">
              stop after attempt {state.maxAttempts}
            </text>
          </svg>
          <dl className="grid grid-cols-2 gap-3">
            <Field term="Model calls, this run">{view.callsThisRun}</Field>
            <Field term="Model calls, best–worst">{range(view.calls)}</Field>
            <Field term="Hypothetical time, this run">{view.msThisRun} ms</Field>
            <Field term="Hypothetical time, best–worst">{range(view.latency, " ms")}</Field>
          </dl>
          <p className="text-xs leading-5 text-muted">
            Per attempt: generate {REFINE_DURATIONS.generate} ms and critique {REFINE_DURATIONS.critique} ms (hypothetical). maxAttempts counts every attempt, the first included: with {state.maxAttempts},
            the loop makes at most {state.maxAttempts} {state.maxAttempts === 1 ? "attempt" : "attempts"}. This scenario has {view.availableCandidates} hand-written {view.availableCandidates === 1 ? "output" : "outputs"}.
          </p>
        </Panel>
        <Panel title="Trace">
          <HandWritten>SQL and critiques are hand-written; validation is real code</HandWritten>
          <ol className="flex flex-col gap-2" aria-label="Attempts">
            {view.trace.attempts.map((a, i) => (
              <li key={a.number} className={`flex flex-col gap-1.5 rounded-lg border-l-4 px-3 py-2 ${a.status === "accepted" ? "border-emerald-400 bg-emerald-400/10" : "border-rose-400 bg-rose-400/5"}`}>
                <span className="text-xs font-semibold text-fg">
                  Attempt {a.number} of at most {state.maxAttempts}
                </span>
                <span className="text-xs text-muted">1 · Generate:</span>
                <code className="font-mono text-[12.5px] break-words text-fg">{a.candidate}</code>
                <span className="text-xs text-muted">
                  2 · Critique: <span className="text-fg">{view.critiques[i]}</span>
                </span>
                <span className={`text-xs ${a.status === "accepted" ? "text-emerald-300" : "text-rose-300"}`}>3 · Validate: {a.status === "accepted" ? "✓ passes" : `✗ ${a.errors.join(" ")}`}</span>
                {a.correction && <span className="text-xs text-muted">↻ Retry with these errors as the correction request.</span>}
              </li>
            ))}
          </ol>
          <p role="status" className={`rounded-lg px-3 py-2 text-sm font-medium ${outcome === "accepted" ? "bg-emerald-400/10 text-emerald-300" : "bg-rose-400/10 text-rose-300"}`}>
            {outcome === "accepted"
              ? `Accepted on attempt ${view.trace.attempts.length}.`
              : outcome === "exhausted"
                ? `Stopped after ${view.trace.attempts.length} ${view.trace.attempts.length === 1 ? "attempt" : "attempts"} without a valid query. The application reports failure instead of looping.`
                : "No outputs to try."}
          </p>
        </Panel>
      </div>
    </div>
  );
}

// ── Explorer H ──────────────────────────────────────────────────────────────

export function ChainingExplorer({ state, dispatch, part }: Props & { part: ChainingPart }) {
  return (
    <div className="flex flex-col gap-4">
      <LiveRegion text={state.announcement} />
      <PartNav explorer="chaining" parts={CHAINING_PARTS} current={part} label="Chaining explorer parts" />
      {part === "workflow" && <WorkflowPart state={state} dispatch={dispatch} />}
      {part === "latency" && <LatencyPart state={state} dispatch={dispatch} />}
      {part === "routing" && <RoutingPart state={state} dispatch={dispatch} />}
      {part === "refinement" && <RefinementPart state={state} dispatch={dispatch} />}
    </div>
  );
}
