"use client";

import { useId } from "react";
import { ROLE_TONES } from "@/components/prompting/palette";
import { DECOMPOSITION_PRESETS, PERSONA_TASK, SCIM_TASK, TICKET_LABELS, VERIFY_SCENARIOS } from "@/content/prompt-engineering/techniques-presets";
import { ROLE_LABELS, type ChatMessage } from "@/lib/prompting/messages";
import type { ShotTechnique } from "@/lib/prompting/demonstrations";
import { textStats } from "@/lib/prompting/prompt-builder";
import {
  MAX_ATTEMPTS_LIMIT,
  deriveContrastiveView,
  deriveDecompositionView,
  deriveDelimiterView,
  derivePersonaView,
  deriveShotView,
  deriveVerifyView,
  type ContrastiveAction,
  type ContrastiveState,
  type DecompositionAction,
  type DecompositionState,
  type DelimiterAction,
  type DelimiterState,
  type PersonaAction,
  type PersonaState,
  type ShotAction,
  type ShotState,
  type VerifyAction,
  type VerifyState,
} from "@/lib/prompting/techniques-state";
import { Choice, IssueList, ItemControls, LiveRegion, Panel, PromptPreview, buttonClass, fieldClass, useFocusAfterChange } from "./ui";

const flagged = (issues: readonly { ids: readonly string[] }[], id: string) => issues.some((i) => i.ids.includes(id));

// ── A. Shot comparison ──────────────────────────────────────────────────────

export function ShotExplorer({ state, dispatch }: { state: ShotState; dispatch: (a: ShotAction) => void }) {
  const view = deriveShotView(state);
  const focus = useFocusAfterChange();
  const base = useId();
  const modes: readonly { id: ShotTechnique; label: string }[] = [
    { id: "zero-shot", label: "Zero-shot" },
    { id: "one-shot", label: "One-shot" },
    { id: "few-shot", label: "Few-shot" },
  ];
  const move = (id: string, direction: -1 | 1) => {
    focus.request(`${id}:${direction === -1 ? "up" : "down"}`, `${id}:${direction === -1 ? "down" : "up"}`);
    dispatch({ type: "move", id, direction });
  };
  const remove = (index: number) => {
    const neighbour = state.demonstrations[index + 1] ?? state.demonstrations[index - 1];
    focus.request(neighbour ? `${neighbour.id}:input` : "add");
    const item = state.demonstrations[index];
    if (item) dispatch({ type: "remove", id: item.id });
  };

  return (
    <div className="flex flex-col gap-4">
      <LiveRegion text={state.announcement} />
      <div className="flex flex-wrap items-center gap-3 rounded-2xl bg-surface p-4">
        <div className="flex flex-wrap gap-2" role="group" aria-label="Switch examples on or off">
          {modes.map((m) => (
            <button key={m.id} type="button" onClick={() => dispatch({ type: "mode", technique: m.id })} className={`rounded-lg border px-3 py-1.5 text-sm focus-visible:outline-2 focus-visible:outline-accent ${view.technique === m.id ? "border-accent bg-accent/10 text-fg" : "border-line text-muted hover:bg-canvas"}`}>
              {m.label}
            </button>
          ))}
        </div>
        <p className="text-sm text-muted" aria-live="polite">
          This prompt is <span className="font-semibold text-fg">{view.technique}</span>: {view.active.length} active {view.active.length === 1 ? "example" : "examples"}.
        </p>
      </div>
      <div className="grid gap-4 lg:grid-cols-2 lg:items-start">
        <Panel title="Task and examples">
          <label className="flex flex-col gap-1 text-xs text-muted">
            Instruction
            <textarea value={state.instruction} onChange={(e) => dispatch({ type: "instruction", text: e.target.value })} className={fieldClass} />
          </label>
          <ol className="flex flex-col gap-2" aria-label="Examples, in prompt order">
            {state.demonstrations.map((d, index) => {
              const active = view.active.some((a) => a.id === d.id);
              return (
                <li key={d.id} className={`flex flex-col gap-2 rounded-xl border-l-4 bg-canvas/40 p-3 ${flagged(view.issues, d.id) ? "border-rose-400" : "border-amber-400"} ${active ? "" : "border-dashed opacity-75"}`}>
                  <div className="flex flex-wrap items-center gap-2">
                    <label className="flex items-center gap-2 text-xs text-muted has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent">
                      <input type="checkbox" checked={d.enabled} onChange={() => dispatch({ type: "toggle", id: d.id })} className="size-4 accent-accent focus-visible:outline-none" />
                      Example {index + 1}
                      <span className="sr-only"> included</span>
                    </label>
                    {!active && <span className="rounded border border-dashed border-line px-1.5 text-[11px] text-muted">not in prompt</span>}
                    <ItemControls noun="example" index={index} count={state.demonstrations.length} id={d.id} focus={focus} onMove={(dir) => move(d.id, dir)} onRemove={() => remove(index)} />
                  </div>
                  <label className="flex flex-col gap-1 text-xs text-muted">
                    Input
                    <textarea ref={focus.register(`${d.id}:input`)} value={d.input} onChange={(e) => dispatch({ type: "edit", id: d.id, field: "input", text: e.target.value })} className={fieldClass} />
                  </label>
                  <label className="flex flex-col gap-1 text-xs text-muted">
                    Output
                    <input value={d.output} list={`${base}-labels`} onChange={(e) => dispatch({ type: "edit", id: d.id, field: "output", text: e.target.value })} className={`${fieldClass} font-mono`} />
                  </label>
                </li>
              );
            })}
          </ol>
          <datalist id={`${base}-labels`}>
            {TICKET_LABELS.map((l) => (
              <option key={l} value={l} />
            ))}
          </datalist>
          <div className="flex flex-wrap gap-2">
            <button type="button" ref={focus.register("add")} onClick={() => { focus.request(`d${state.nextId}:input`); dispatch({ type: "add" }); }} className={buttonClass}>
              Add example
            </button>
            <button type="button" onClick={() => dispatch({ type: "addConflict" })} className={buttonClass}>
              Add a conflicting example
            </button>
            <button type="button" onClick={() => dispatch({ type: "reset" })} className={buttonClass}>
              Reset
            </button>
          </div>
          <label className="flex flex-col gap-1 text-xs text-muted">
            New ticket (deliberately ambiguous: billing or account access?)
            <textarea value={state.query} onChange={(e) => dispatch({ type: "query", text: e.target.value })} className={fieldClass} />
          </label>
          <IssueList issues={view.issues} label="Example checks" />
        </Panel>
        <div className="flex flex-col gap-3">
          <PromptPreview label={`Current prompt (${view.technique})`} text={view.prompt} stats={view.stats} tone="border-accent/60" />
          <PromptPreview label="Same task, zero-shot" text={view.zeroShot} stats={view.zeroShotStats} />
          <p className="text-xs leading-5 text-muted">
            The examples add {view.stats.characters - view.zeroShotStats.characters} characters (code points, not tokens) to every request. Whether they improve answers can only be measured by
            evaluating outputs; no model is called here.
          </p>
        </div>
      </div>
    </div>
  );
}

// ── B. Role prompting ───────────────────────────────────────────────────────

function MessageList({ title, messages }: { title: string; messages: readonly ChatMessage[] }) {
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <p className="text-xs font-medium text-fg">{title}</p>
      {messages.map((m) => (
        <div key={m.id} className={`rounded-lg border-l-4 px-3 py-1.5 ${ROLE_TONES[m.role].border} ${ROLE_TONES[m.role].bg}`}>
          <span className={`text-[11px] font-medium ${ROLE_TONES[m.role].text}`}>{ROLE_LABELS[m.role]} message</span>
          <p className="text-sm break-words whitespace-pre-wrap text-fg">{m.content}</p>
        </div>
      ))}
    </div>
  );
}

export function RoleExplorer({ state, dispatch }: { state: PersonaState; dispatch: (a: PersonaAction) => void }) {
  const view = derivePersonaView(state, PERSONA_TASK);
  const options = state.personas.map((p) => ({ id: p.id, label: p.label }));
  return (
    <div className="flex flex-col gap-4">
      <p className="rounded-xl border border-line bg-canvas/40 px-4 py-3 text-sm leading-6 text-muted">
        Task for both: <span className="text-fg">{PERSONA_TASK.task}</span> The query under review: <code className="font-mono text-blue-300">{PERSONA_TASK.context.split("\n")[0]}</code>
      </p>
      <div className="grid gap-4 lg:grid-cols-2">
        {(["left", "right"] as const).map((side) => {
          const chosen = state.personas.find((p) => p.id === state[side]);
          const compared = view.compared.find((c) => c.persona.id === state[side]);
          return (
            <Panel key={side} title={side === "left" ? "Persona A" : "Persona B"}>
              <label className="flex flex-col gap-1 text-xs text-muted">
                Persona
                <select value={state[side]} onChange={(e) => dispatch({ type: "select", side, id: e.target.value })} className="rounded-md border border-line bg-canvas px-2 py-1.5 text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent">
                  {options.map((o) => (
                    <option key={o.id} value={o.id}>
                      {o.label}
                    </option>
                  ))}
                </select>
              </label>
              {chosen && (
                <label className="flex flex-col gap-1 text-xs text-muted">
                  Persona instruction (editable)
                  <textarea value={chosen.instruction} onChange={(e) => dispatch({ type: "edit", id: chosen.id, instruction: e.target.value })} className={`${fieldClass} border-violet-400/60`} />
                </label>
              )}
              {compared && <PromptPreview label={`Prompt as ${compared.persona.label}`} text={compared.prompt} stats={textStats(compared.prompt)} tone="border-violet-400/50" />}
            </Panel>
          );
        })}
      </div>
      <p className="text-xs text-muted">Only the ROLE section differs between the two prompts; the task, context and output format are identical, so any difference in answers comes from the persona alone.</p>
      {view.placements && (
        <Panel title="Persona versus message role: the same words, two placements">
          <div className="grid gap-4 md:grid-cols-2">
            <MessageList title="Persona A as a system instruction (set by the application)" messages={view.placements.asSystem} />
            <MessageList title="Persona A typed inside the user's message" messages={view.placements.inUserMessage} />
          </div>
          <p className="text-sm leading-6 text-muted">
            A persona is an instruction written in text. A message role (system, user, assistant) is a field of the request that says who sent the text. Providers train models to weigh system
            instructions above user messages, and a user can rewrite their own message but not yours. Personas steer perspective and tone; they do not add knowledge.
          </p>
          <button type="button" onClick={() => dispatch({ type: "reset" })} className={`${buttonClass} self-start`}>
            Reset personas
          </button>
        </Panel>
      )}
    </div>
  );
}

// ── C. Contrastive examples ─────────────────────────────────────────────────

export function ContrastiveExplorer({ state, dispatch }: { state: ContrastiveState; dispatch: (a: ContrastiveAction) => void }) {
  const view = deriveContrastiveView(state, SCIM_TASK);
  const focus = useFocusAfterChange();
  const move = (id: string, direction: -1 | 1) => {
    focus.request(`${id}:${direction === -1 ? "up" : "down"}`, `${id}:${direction === -1 ? "down" : "up"}`);
    dispatch({ type: "move", id, direction });
  };
  const remove = (index: number) => {
    const neighbour = state.examples[index + 1] ?? state.examples[index - 1];
    focus.request(neighbour ? `${neighbour.id}:input` : "add");
    const item = state.examples[index];
    if (item) dispatch({ type: "remove", id: item.id });
  };
  return (
    <div className="grid gap-4 lg:grid-cols-2 lg:items-start">
      <LiveRegion text={state.announcement} />
      <Panel title="Examples">
        <p className="text-xs leading-5 text-muted">{SCIM_TASK.instruction}</p>
        <ol className="flex flex-col gap-2" aria-label="Contrastive examples, in order">
          {state.examples.map((e, index) => {
            const good = e.kind === "positive";
            return (
              <li key={e.id} className={`flex flex-col gap-2 rounded-xl border-l-4 bg-canvas/40 p-3 ${flagged(view.issues, e.id) ? "border-amber-400" : good ? "border-emerald-400" : "border-dashed border-rose-400"}`}>
                <div className="flex flex-wrap items-center gap-2">
                  <label className="flex items-center gap-1.5 text-xs text-muted">
                    <span className="sr-only">Kind of example {index + 1}</span>
                    <select value={e.kind} onChange={(ev) => dispatch({ type: "kind", id: e.id, kind: ev.target.value === "negative" ? "negative" : "positive" })} className={`rounded-md border border-line bg-canvas px-2 py-1 text-sm font-semibold focus-visible:outline-2 focus-visible:outline-accent ${good ? "text-emerald-300" : "text-rose-300"}`}>
                      <option value="positive">✓ GOOD</option>
                      <option value="negative">✗ AVOID</option>
                    </select>
                  </label>
                  {flagged(view.issues, e.id) && <span className="text-[11px] text-amber-300">see checks</span>}
                  <ItemControls noun="example" index={index} count={state.examples.length} id={e.id} focus={focus} onMove={(dir) => move(e.id, dir)} onRemove={() => remove(index)} />
                </div>
                <div className="grid gap-2 sm:grid-cols-2">
                  <label className="flex flex-col gap-1 text-xs text-muted">
                    Source field
                    <input ref={focus.register(`${e.id}:input`)} value={e.input} onChange={(ev) => dispatch({ type: "edit", id: e.id, field: "input", text: ev.target.value })} className={`${fieldClass} font-mono`} />
                  </label>
                  <label className="flex flex-col gap-1 text-xs text-muted">
                    SCIM path
                    <input value={e.output} onChange={(ev) => dispatch({ type: "edit", id: e.id, field: "output", text: ev.target.value })} className={`${fieldClass} font-mono`} />
                  </label>
                </div>
                <label className="flex flex-col gap-1 text-xs text-muted">
                  Why
                  <input value={e.explanation} onChange={(ev) => dispatch({ type: "edit", id: e.id, field: "explanation", text: ev.target.value })} className={fieldClass} />
                </label>
              </li>
            );
          })}
        </ol>
        <div className="flex flex-wrap gap-2">
          <button type="button" ref={focus.register("add")} onClick={() => { focus.request(`c${state.nextId}:input`); dispatch({ type: "add", kind: "positive" }); }} className={buttonClass}>
            Add GOOD
          </button>
          <button type="button" onClick={() => { focus.request(`c${state.nextId}:input`); dispatch({ type: "add", kind: "negative" }); }} className={buttonClass}>
            Add AVOID
          </button>
          <button type="button" onClick={() => dispatch({ type: "addContradiction" })} className={buttonClass}>
            Add a contradicting example
          </button>
          <button type="button" onClick={() => dispatch({ type: "reset" })} className={buttonClass}>
            Reset
          </button>
        </div>
        <IssueList issues={view.issues} label="Contrastive checks" />
      </Panel>
      <div className="flex flex-col gap-3">
        <PromptPreview label="Contrastive prompt" text={view.prompt} stats={view.stats} />
        <p className="text-xs leading-5 text-muted">Paths follow the SCIM 2.0 core User schema (RFC 7643) and filter syntax (RFC 7644). The mappings are written by hand.</p>
      </div>
    </div>
  );
}

// ── D. Delimiters ───────────────────────────────────────────────────────────

export function DelimiterExplorer({ state, dispatch }: { state: DelimiterState; dispatch: (a: DelimiterAction) => void }) {
  const view = deriveDelimiterView(state);
  const name = useId();
  let cursor = 0;
  const parts: { text: string; reason?: string }[] = [];
  for (const h of view.hints) {
    if (h.start < cursor) continue;
    if (h.start > cursor) parts.push({ text: state.content.slice(cursor, h.start) });
    parts.push({ text: state.content.slice(h.start, h.end), reason: h.reason });
    cursor = h.end;
  }
  if (cursor < state.content.length) parts.push({ text: state.content.slice(cursor) });
  return (
    <div className="flex flex-col gap-4">
      <Choice
        legend="Delimiter style"
        name={name}
        value={state.style}
        options={[
          { id: "markdown", label: "Markdown" },
          { id: "xml", label: "XML-style" },
          { id: "json", label: "JSON" },
        ]}
        onChange={(style) => dispatch({ type: "style", style })}
      />
      <div className="grid gap-4 lg:grid-cols-2 lg:items-start">
        <div className="flex flex-col gap-3">
          <section aria-label="Trusted instructions" className="flex flex-col gap-2 rounded-2xl border-2 border-emerald-400/70 bg-emerald-400/5 p-4">
            <p className="text-xs font-semibold text-emerald-300">TRUSTED · written by the application</p>
            <label className="flex flex-col gap-1 text-xs text-muted">
              Instructions
              <textarea value={state.instructions} onChange={(e) => dispatch({ type: "edit", field: "instructions", text: e.target.value })} className={fieldClass} />
            </label>
          </section>
          <section aria-label="Untrusted document" className="flex flex-col gap-2 rounded-2xl border-2 border-dashed border-amber-400/70 bg-amber-400/5 p-4">
            <p className="text-xs font-semibold text-amber-300">UNTRUSTED · data (synthetic)</p>
            <label className="flex flex-col gap-1 text-xs text-muted">
              Document title
              <input value={state.title} onChange={(e) => dispatch({ type: "edit", field: "title", text: e.target.value })} className={fieldClass} />
            </label>
            <label className="flex flex-col gap-1 text-xs text-muted">
              Document content
              <textarea value={state.content} onChange={(e) => dispatch({ type: "edit", field: "content", text: e.target.value })} className={`${fieldClass} font-mono`} />
            </label>
            <p className="text-xs text-muted">Phrases a simple heuristic flags as injected instructions ({view.hints.length}):</p>
            <p className="rounded-lg bg-canvas p-2 font-mono text-[12.5px] leading-6 break-words whitespace-pre-wrap text-fg">
              {parts.map((p, i) =>
                p.reason ? (
                  <span key={i} className="rounded bg-rose-400/20 px-0.5 text-rose-200 underline decoration-rose-400 decoration-wavy underline-offset-4" title={p.reason}>
                    {p.text}
                    <span className="sr-only"> (flagged: {p.reason})</span>
                  </span>
                ) : (
                  <span key={i}>{p.text}</span>
                ),
              )}
            </p>
          </section>
          <button type="button" onClick={() => dispatch({ type: "reset" })} className={`${buttonClass} self-start`}>
            Reset
          </button>
        </div>
        <div className="flex flex-col gap-3">
          <PromptPreview label={`${state.style === "xml" ? "XML-style" : state.style === "json" ? "JSON" : "Markdown"} prompt`} text={view.prompt} stats={view.stats} />
          <div className="rounded-xl border border-rose-400/40 bg-rose-400/5 px-4 py-3 text-sm leading-6 text-fg">
            <p className="font-medium text-rose-300">Delimiters are not a security boundary.</p>
            <p className="text-muted">
              Escaping keeps the fake closing tag inside the document, so the prompt&apos;s structure survives. The model still reads the injected request and may follow it. Protect actions in code:
              least privilege, output validation and human approval for consequential steps. The highlighter is a short pattern list, not a defence.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

// ── E. Task decomposition ───────────────────────────────────────────────────

export function DecompositionExplorer({ state, dispatch }: { state: DecompositionState; dispatch: (a: DecompositionAction) => void }) {
  const view = deriveDecompositionView(state);
  const focus = useFocusAfterChange();
  const name = useId();
  const move = (id: string, direction: -1 | 1) => {
    focus.request(`${id}:${direction === -1 ? "up" : "down"}`, `${id}:${direction === -1 ? "down" : "up"}`);
    dispatch({ type: "move", id, direction });
  };
  const remove = (index: number) => {
    const neighbour = state.steps[index + 1] ?? state.steps[index - 1];
    focus.request(neighbour ? `${neighbour.id}:title` : "add");
    const item = state.steps[index];
    if (item) dispatch({ type: "remove", id: item.id });
  };
  return (
    <div className="flex flex-col gap-4">
      <LiveRegion text={state.announcement} />
      <Choice legend="Preset" name={name} value={state.presetId} options={DECOMPOSITION_PRESETS.map((p) => ({ id: p.id, label: p.label }))} onChange={(presetId) => dispatch({ type: "preset", presetId })} />
      <p className="text-sm text-muted">
        Goal: <span className="text-fg">{view.goal}</span>
      </p>
      <div className="grid gap-4 lg:grid-cols-2 lg:items-start">
        <Panel title="Steps">
          <ol className="flex flex-col gap-2" aria-label="Task steps, in order">
            {state.steps.map((s, index) => (
              <li key={s.id} className="flex flex-col gap-2 rounded-xl border-l-4 border-sky-400 bg-canvas/40 p-3">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-xs text-muted">Step {index + 1}</span>
                  <ItemControls noun="step" index={index} count={state.steps.length} id={s.id} focus={focus} onMove={(dir) => move(s.id, dir)} onRemove={() => remove(index)} />
                </div>
                <label className="flex flex-col gap-1 text-xs text-muted">
                  Title
                  <input ref={focus.register(`${s.id}:title`)} value={s.title} onChange={(e) => dispatch({ type: "edit", id: s.id, field: "title", text: e.target.value })} className={fieldClass} />
                </label>
                <label className="flex flex-col gap-1 text-xs text-muted">
                  Instruction
                  <textarea value={s.instruction} onChange={(e) => dispatch({ type: "edit", id: s.id, field: "instruction", text: e.target.value })} className={fieldClass} />
                </label>
              </li>
            ))}
          </ol>
          <div className="flex flex-wrap gap-2">
            <button type="button" ref={focus.register("add")} onClick={() => { focus.request(`s${state.nextId}:title`); dispatch({ type: "add" }); }} className={buttonClass}>
              Add step
            </button>
            <button type="button" onClick={() => dispatch({ type: "reset" })} className={buttonClass}>
              Reset
            </button>
          </div>
        </Panel>
        <div className="flex flex-col gap-3">
          <PromptPreview label="Single call: one prompt, numbered steps" text={view.prompt} stats={view.stats} tone="border-sky-400/60" />
          <Panel title="Multi-call: one call per step (conceptual workflow, not executed)">
            <ol className="flex flex-col gap-1" aria-label="Planned calls">
              {view.calls.map((c, i) => (
                <li key={c.number} className="flex flex-col gap-1">
                  <div className="rounded-lg border-l-4 border-violet-400 bg-violet-400/10 px-3 py-2">
                    <p className="text-sm font-medium text-fg">
                      Call {c.number}: {c.title}
                    </p>
                    <p className="text-xs text-muted">Receives: {c.inputs.join(" · ")}</p>
                    {c.instruction && <p className="text-xs text-muted">Instruction: {c.instruction}</p>}
                  </div>
                  <p className="pl-4 text-xs text-emerald-300">
                    <span aria-hidden="true">↳ </span>
                    {c.checkpoint}
                  </p>
                  {i < view.calls.length - 1 && (
                    <span aria-hidden="true" className="pl-6 text-xs text-muted">
                      ↓
                    </span>
                  )}
                </li>
              ))}
            </ol>
            <p className="text-xs leading-5 text-muted">
              {view.calls.length} calls instead of 1: more requests and latency, in exchange for a checkpoint after every step. Nothing here runs a model; the diagram describes an architecture.
            </p>
          </Panel>
        </div>
      </div>
    </div>
  );
}

// ── F. Generate and verify ──────────────────────────────────────────────────

export function VerifyExplorer({ state, dispatch }: { state: VerifyState; dispatch: (a: VerifyAction) => void }) {
  const trace = deriveVerifyView(state);
  const scenario = VERIFY_SCENARIOS.find((s) => s.id === state.scenarioId);
  const name = useId();
  const limitId = useId();
  return (
    <div className="flex flex-col gap-4">
      <p className="rounded-xl border border-amber-400/50 bg-amber-400/5 px-4 py-3 text-sm leading-6 text-fg">
        No model is involved. The candidates below are <strong>hand-written</strong> stand-ins for successive model outputs. The checks are real: deterministic TypeScript validators running in your
        browser.
      </p>
      <div className="flex flex-wrap items-end gap-4">
        <Choice legend="Scenario" name={name} value={state.scenarioId} options={VERIFY_SCENARIOS.map((s) => ({ id: s.id, label: s.label }))} onChange={(id) => dispatch({ type: "scenario", id })} />
        <label htmlFor={limitId} className="flex flex-col gap-1 text-xs text-muted">
          Maximum attempts
          <select id={limitId} value={state.maxAttempts} onChange={(e) => dispatch({ type: "maxAttempts", value: Number(e.target.value) })} className="rounded-md border border-line bg-canvas px-2 py-1.5 text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent">
            {Array.from({ length: MAX_ATTEMPTS_LIMIT }, (_, i) => i + 1).map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </label>
        <button type="button" onClick={() => dispatch({ type: "reset" })} className={buttonClass}>
          Reset candidates
        </button>
      </div>
      <p className="text-sm text-muted">
        Check: <span className="text-fg">{scenario?.check}</span>
      </p>
      <div className="grid gap-4 lg:grid-cols-2 lg:items-start">
        <Panel title="Hand-written candidates (editable)">
          {state.candidates.map((c, i) => (
            <label key={i} className="flex flex-col gap-1 text-xs text-muted">
              Candidate {i + 1} (stands in for attempt {i + 1})
              <textarea value={c} onChange={(e) => dispatch({ type: "candidate", index: i, text: e.target.value })} className={`${fieldClass} font-mono`} />
            </label>
          ))}
        </Panel>
        <Panel title="Verification trace">
          <ol className="flex flex-col gap-2" aria-label="Attempts">
            {trace.attempts.map((a) => (
              <li key={a.number} className={`flex flex-col gap-1.5 rounded-lg border-l-4 px-3 py-2 ${a.status === "accepted" ? "border-emerald-400 bg-emerald-400/10" : "border-rose-400 bg-rose-400/5"}`}>
                <span className={`text-xs font-semibold ${a.status === "accepted" ? "text-emerald-300" : "text-rose-300"}`}>
                  Attempt {a.number} of at most {state.maxAttempts}: {a.status === "accepted" ? "✓ accepted" : "✗ rejected"}
                </span>
                {a.errors.length > 0 && (
                  <ul className="list-disc pl-5 text-sm leading-6 text-fg">
                    {a.errors.map((e) => (
                      <li key={e}>{e}</li>
                    ))}
                  </ul>
                )}
                {a.correction && (
                  <details className="text-xs">
                    <summary className="cursor-pointer rounded text-blue-300 focus-visible:outline-2 focus-visible:outline-accent">Correction request sent before attempt {a.number + 1}</summary>
                    <pre className="mt-1 font-mono whitespace-pre-wrap text-muted">{a.correction}</pre>
                  </details>
                )}
              </li>
            ))}
          </ol>
          <p role="status" className={`rounded-lg px-3 py-2 text-sm font-medium ${trace.outcome === "accepted" ? "bg-emerald-400/10 text-emerald-300" : "bg-rose-400/10 text-rose-300"}`}>
            {trace.outcome === "accepted"
              ? `Accepted on attempt ${trace.attempts.length}.`
              : trace.outcome === "exhausted"
                ? `Stopped after ${trace.attempts.length} ${trace.attempts.length === 1 ? "attempt" : "attempts"}: no candidate passed. The application reports failure instead of retrying forever.`
                : "No candidates."}
          </p>
        </Panel>
      </div>
    </div>
  );
}
