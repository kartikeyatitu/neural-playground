import type { ReactNode } from "react";
import { RichText } from "@/components/learn/lesson/RichText";
import type { FigureMessage, PromptingFigure as Figure } from "@/content/prompt-engineering/figure-types";
import { ROLE_LABELS } from "@/lib/prompting/messages";
import { PROMPT_SECTION_HEADINGS } from "@/lib/prompting/prompt-builder";
import { ROLE_TONES, SECTION_TONES } from "./palette";

/**
 * The Prompt Engineering Learn figures. A Server Component: every figure is static HTML or SVG,
 * so none of them adds client JavaScript. Data comes from content/prompt-engineering/lesson-figures.ts.
 */

function Frame({ caption, note, children }: { caption: string; note: string; children: ReactNode }) {
  return (
    <figure className="flex min-w-0 flex-col gap-4 rounded-2xl bg-surface p-5 sm:p-6">
      <figcaption className="font-medium text-fg">{caption}</figcaption>
      {children}
      <p className="border-t border-line pt-3 text-xs leading-5 text-muted">
        <RichText text={note} />
      </p>
    </figure>
  );
}

function RoleChip({ role }: { role: FigureMessage["role"] }) {
  const tone = ROLE_TONES[role];
  return <span className={`shrink-0 rounded-md border px-1.5 py-0.5 font-mono text-[11px] ${tone.border} ${tone.text}`}>{ROLE_LABELS[role]}</span>;
}

function MessageRow({ message, dimmed = false, label }: { message: FigureMessage; dimmed?: boolean; label?: string }) {
  const tone = ROLE_TONES[message.role];
  return (
    <div className={`flex min-w-0 flex-col gap-1 rounded-lg border-l-4 px-3 py-2 ${tone.border} ${dimmed ? "border-dashed bg-transparent opacity-60" : tone.bg}`}>
      <div className="flex flex-wrap items-center gap-2">
        <RoleChip role={message.role} />
        {label && <span className="text-xs text-muted">{label}</span>}
      </div>
      <p className={`text-sm break-words ${dimmed ? "text-muted line-through decoration-muted/60" : "text-fg"}`}>{message.content}</p>
    </div>
  );
}

function Anatomy({ figure }: { figure: Extract<Figure, { kind: "anatomy" }> }) {
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <ol className="flex flex-col gap-2">
        {figure.sections.map((section) => {
          const tone = SECTION_TONES[section.id];
          return (
            <li key={section.id} className={`grid gap-2 rounded-lg border-l-4 px-3 py-2 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] md:gap-4 ${tone.border} ${tone.bg}`}>
              <div className="min-w-0">
                <p className={`font-mono text-xs font-semibold ${tone.text}`}>{section.heading}</p>
                <p className="font-mono text-sm break-words whitespace-pre-wrap text-fg">{section.content}</p>
              </div>
              <p className="text-sm leading-6 text-muted">
                <span className="sr-only">What it contributes: </span>
                {section.contribution}
              </p>
            </li>
          );
        })}
      </ol>
      <details className="rounded-lg border border-line bg-canvas/40 px-3 py-2 text-sm">
        <summary className="cursor-pointer rounded text-blue-300 focus-visible:outline-2 focus-visible:outline-accent">Show the assembled text ({figure.characters} characters)</summary>
        <pre className="mt-2 overflow-x-auto font-mono text-[13px] leading-6 whitespace-pre-wrap text-fg">{figure.assembled}</pre>
      </details>
    </Frame>
  );
}

function Ablation({ figure }: { figure: Extract<Figure, { kind: "ablation" }> }) {
  const column = (title: string, withoutRemoved: boolean) => (
    <div className="flex min-w-0 flex-col gap-2">
      <h4 className="text-sm font-medium text-fg">{title}</h4>
      <ol className="flex flex-col gap-1.5">
        {figure.complete.map((section) => {
          const removed = withoutRemoved && section.id === figure.removed;
          const tone = SECTION_TONES[section.id];
          return (
            <li key={section.id} className={`rounded-lg border-l-4 px-3 py-1.5 ${tone.border} ${removed ? "border-dashed opacity-70" : tone.bg}`}>
              <p className={`font-mono text-xs font-semibold ${tone.text}`}>
                {section.heading}
                {removed && <span className="ml-2 font-sans font-normal text-rose-300">removed</span>}
              </p>
              <p className={`font-mono text-[13px] break-words ${removed ? "text-muted line-through" : "text-fg"}`}>{section.content}</p>
            </li>
          );
        })}
      </ol>
    </div>
  );
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <div className="grid gap-4 md:grid-cols-2">
        {column("Complete prompt", false)}
        {column(`Without ${PROMPT_SECTION_HEADINGS[figure.removed]}`, true)}
      </div>
      <p className="rounded-lg border border-rose-400/40 bg-rose-400/5 px-3 py-2 text-sm leading-6 text-fg">
        <span className="font-medium text-rose-300">Now left open: </span>
        <RichText text={figure.leftOpen} />
      </p>
    </Frame>
  );
}

/** Vertical layers so the SVG stays readable on a 390 px screen. */
function Guarantees({ figure }: { figure: Extract<Figure, { kind: "guarantees" }> }) {
  const box = "fill-canvas stroke-[1.5]";
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <svg viewBox="0 0 360 470" role="img" aria-labelledby="fig-guarantees-desc" className="mx-auto w-full max-w-md">
        <desc id="fig-guarantees-desc">
          The prompt asks for read-only SQL and influences the model, whose output is any text. That text then passes three application checks: a parser that accepts only one SELECT statement, column rules that reject the salary column, and a database role with read-only permissions. Only then does it reach the database.
        </desc>
        <defs>
          <marker id="fig-guarantees-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 10 5 0 10z" className="fill-muted" />
          </marker>
        </defs>
        <g className="text-rose-400">
          <rect x="20" y="10" width="320" height="62" rx="10" className={box} stroke="currentColor" strokeDasharray="6 4" />
          <text x="36" y="34" className="fill-rose-300 text-[13px] font-semibold">PROMPT · requests</text>
          <text x="36" y="56" className="fill-fg font-mono text-[12px]">“Generate only read-only SQL.”</text>
        </g>
        <text x="180" y="98" textAnchor="middle" className="fill-muted text-[12px]">influences (probabilistic)</text>
        <line x1="180" y1="74" x2="180" y2="122" stroke="currentColor" className="text-muted" markerEnd="url(#fig-guarantees-arrow)" />
        <rect x="20" y="126" width="320" height="50" rx="10" className={`${box} stroke-line`} />
        <text x="36" y="148" className="fill-fg text-[13px] font-semibold">Model output</text>
        <text x="36" y="166" className="fill-muted text-[12px]">any text: usually right, never guaranteed</text>
        <line x1="180" y1="178" x2="180" y2="204" stroke="currentColor" className="text-muted" markerEnd="url(#fig-guarantees-arrow)" />
        <g className="text-emerald-400">
          <rect x="10" y="208" width="340" height="196" rx="12" fill="none" stroke="currentColor" strokeWidth="1.5" />
          <text x="26" y="230" className="fill-emerald-300 text-[13px] font-semibold">APPLICATION · enforces (deterministic)</text>
          {[
            ["1. Parse", "accept exactly one SELECT statement"],
            ["2. Column rules", "reject any query that reads salary"],
            ["3. Database role", "read-only grants: writes are refused"],
          ].map(([title, detail], i) => (
            <g key={title}>
              <rect x="26" y={244 + i * 52} width="308" height="44" rx="8" className={box} stroke="currentColor" />
              <text x="40" y={262 + i * 52} className="fill-fg text-[12.5px] font-semibold">{title}</text>
              <text x="40" y={279 + i * 52} className="fill-muted text-[12px]">{detail}</text>
            </g>
          ))}
        </g>
        <line x1="180" y1="406" x2="180" y2="430" stroke="currentColor" className="text-muted" markerEnd="url(#fig-guarantees-arrow)" />
        <rect x="120" y="434" width="120" height="32" rx="8" className={`${box} stroke-line`} />
        <text x="180" y="455" textAnchor="middle" className="fill-fg text-[13px]">Database</text>
      </svg>
    </Frame>
  );
}

function StringVsMessages({ figure }: { figure: Extract<Figure, { kind: "stringVsMessages" }> }) {
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <div className="grid gap-4 md:grid-cols-2">
        <div className="flex min-w-0 flex-col gap-2">
          <h4 className="text-sm font-medium text-fg">One string</h4>
          <pre className="overflow-x-auto rounded-lg border border-line bg-canvas p-3 font-mono text-[13px] leading-6 whitespace-pre-wrap text-fg">{figure.single}</pre>
        </div>
        <div className="flex min-w-0 flex-col gap-2">
          <h4 className="text-sm font-medium text-fg">A list of messages</h4>
          <ol className="flex flex-col gap-1.5">
            {figure.messages.map((message, i) => (
              <li key={i}>
                <MessageRow message={message} />
              </li>
            ))}
          </ol>
        </div>
      </div>
    </Frame>
  );
}

function Conversation({ figure }: { figure: Extract<Figure, { kind: "conversation" }> }) {
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex min-w-0 flex-col gap-2">
          <h4 className="text-sm font-medium text-fg">Conversation history, in order</h4>
          <ol className="flex flex-col gap-2">
            {figure.messages.map((message, i) => (
              <li key={i} className="flex flex-col gap-1">
                <MessageRow message={message} label={`turn ${i + 1}`} />
                {message.annotation && <p className="pl-4 text-xs leading-5 text-muted">↳ {message.annotation}</p>}
              </li>
            ))}
          </ol>
        </div>
        <div className="flex min-w-0 flex-col gap-2">
          <h4 className="text-sm font-medium text-fg">A request without history</h4>
          <ol className="flex flex-col gap-2">
            {figure.messages.map((message, i) => (
              <li key={i}>
                <MessageRow message={message} dimmed={!figure.sentWithoutHistory[i]} label={figure.sentWithoutHistory[i] ? "sent" : "not sent"} />
              </li>
            ))}
          </ol>
        </div>
      </div>
    </Frame>
  );
}

function RequestGrowth({ figure }: { figure: Extract<Figure, { kind: "requestGrowth" }> }) {
  const max = Math.max(...figure.requests.map((r) => r.characters));
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <ol className="flex flex-col gap-3">
        {figure.requests.map((request) => (
          <li key={request.label} className="flex flex-col gap-1.5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <span className="text-sm font-medium text-fg">{request.label}</span>
              <span className="font-mono text-xs text-muted">
                {request.roles.length} messages · {request.characters} characters
              </span>
            </div>
            <div className="flex flex-wrap gap-1" aria-label={`Messages in ${request.label}: ${request.roles.map((r) => ROLE_LABELS[r]).join(", ")}`}>
              {request.roles.map((role, i) => (
                <RoleChip key={i} role={role} />
              ))}
            </div>
            <div aria-hidden="true" className="h-2 rounded-full bg-line">
              <div className="h-full rounded-full bg-accent" style={{ width: `${(request.characters / max) * 100}%` }} />
            </div>
          </li>
        ))}
      </ol>
    </Frame>
  );
}

function Statefulness({ figure }: { figure: Extract<Figure, { kind: "statefulness" }> }) {
  const lane = (y: number, title: string, appText: string, arrowText: string, providerText: string, storeText: string | null) => (
    <g>
      <text x="16" y={y} className="fill-fg text-[13px] font-semibold">{title}</text>
      <rect x="16" y={y + 12} width="132" height="78" rx="10" className="fill-canvas stroke-line" strokeWidth="1.5" />
      <text x="82" y={y + 36} textAnchor="middle" className="fill-fg text-[12.5px] font-semibold">Your app</text>
      <text x="82" y={y + 56} textAnchor="middle" className="fill-muted text-[11.5px]">{appText}</text>
      <line x1="150" y1={y + 51} x2="208" y2={y + 51} stroke="currentColor" className="text-muted" markerEnd="url(#fig-state-arrow)" />
      <text x="179" y={y + 42} textAnchor="middle" className="fill-muted text-[11px]">{arrowText}</text>
      <rect x="212" y={y + 12} width="132" height="78" rx="10" className="fill-canvas stroke-line" strokeWidth="1.5" />
      <text x="278" y={y + 36} textAnchor="middle" className="fill-fg text-[12.5px] font-semibold">Provider</text>
      <text x="278" y={y + 56} textAnchor="middle" className="fill-muted text-[11.5px]">{providerText}</text>
      {storeText && <text x="278" y={y + 74} textAnchor="middle" className="fill-orange-300 text-[11.5px]">{storeText}</text>}
    </g>
  );
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <svg viewBox="0 0 360 250" role="img" aria-labelledby="fig-state-desc" className="mx-auto w-full max-w-md">
        <desc id="fig-state-desc">
          Stateless: your application stores the history and sends every message with each request; the provider keeps nothing between requests. Server-managed: your application sends only the new message and a conversation ID; the provider stores the history and gives it to the model.
        </desc>
        <defs>
          <marker id="fig-state-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 10 5 0 10z" className="fill-muted" />
          </marker>
        </defs>
        {lane(20, "Stateless API", "stores history", "all messages", "keeps nothing", null)}
        {lane(140, "Server-managed state", "stores an ID", "new msg + ID", "looks up the ID", "stores history")}
      </svg>
    </Frame>
  );
}

function PriorityTrust({ figure }: { figure: Extract<Figure, { kind: "priorityTrust" }> }) {
  const priorityLabel = { higher: "Higher authority", lower: "Lower authority", none: "No instruction authority" } as const;
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <ul className="grid gap-2 md:grid-cols-2">
        {figure.items.map((item) => (
          <li key={item.source} className={`flex flex-col gap-1.5 rounded-lg border-l-4 px-3 py-2 ${ROLE_TONES[item.role].border} ${ROLE_TONES[item.role].bg}`}>
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm font-medium text-fg">{item.source}</span>
              <span className="rounded-md border border-line px-1.5 py-0.5 text-[11px] text-muted">{priorityLabel[item.priority]}</span>
            </div>
            <p className="text-sm leading-6 text-muted">
              <span className="text-fg">Is it true? </span>
              {item.trust}
            </p>
          </li>
        ))}
      </ul>
    </Frame>
  );
}

function ShotSpectrum({ figure }: { figure: Extract<Figure, { kind: "shotSpectrum" }> }) {
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <ol className="grid gap-3 lg:grid-cols-3">
        {figure.variants.map((v) => (
          <li key={v.technique} className="flex min-w-0 flex-col gap-2 rounded-xl border border-line bg-canvas/40 p-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <span className="font-medium text-fg">{v.technique}</span>
              <span className="font-mono text-xs text-muted">
                {v.examples} {v.examples === 1 ? "example" : "examples"} · {v.characters} characters
              </span>
            </div>
            <pre tabIndex={0} aria-label={`${v.technique} prompt`} className="max-h-64 overflow-auto rounded-lg bg-canvas p-2 font-mono text-[12px] leading-5 whitespace-pre-wrap text-fg focus-visible:outline-2 focus-visible:outline-accent">
              {v.prompt}
            </pre>
          </li>
        ))}
      </ol>
    </Frame>
  );
}

function PersonaPlacement({ figure }: { figure: Extract<Figure, { kind: "personaPlacement" }> }) {
  const column = (title: string, messages: readonly FigureMessage[]) => (
    <div className="flex min-w-0 flex-col gap-2">
      <h4 className="text-sm font-medium text-fg">{title}</h4>
      <ol className="flex flex-col gap-1.5">
        {messages.map((m, i) => (
          <li key={i}>
            <MessageRow message={m} />
          </li>
        ))}
      </ol>
    </div>
  );
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <div className="grid gap-4 md:grid-cols-2">
        {column("Persona as a system instruction", figure.asSystem)}
        {column("Persona inside the user's message", figure.inUserMessage)}
      </div>
    </Frame>
  );
}

function Contrastive({ figure }: { figure: Extract<Figure, { kind: "contrastive" }> }) {
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <ul className="grid gap-2 md:grid-cols-2">
        {figure.examples.map((e, i) => {
          const good = e.kind === "positive";
          return (
            <li key={i} className={`flex flex-col gap-1 rounded-lg border-l-4 px-3 py-2 ${good ? "border-emerald-400 bg-emerald-400/10" : "border-dashed border-rose-400 bg-rose-400/5"}`}>
              <span className={`text-xs font-semibold ${good ? "text-emerald-300" : "text-rose-300"}`}>
                <span aria-hidden="true">{good ? "✓ " : "✗ "}</span>
                {good ? "GOOD" : "AVOID"}
              </span>
              <p className="font-mono text-[13px] break-words text-fg">
                {e.input} → {e.output}
              </p>
              <p className="text-sm leading-6 text-muted">{e.explanation}</p>
            </li>
          );
        })}
      </ul>
    </Frame>
  );
}

function TrustZones({ figure }: { figure: Extract<Figure, { kind: "trustZones" }> }) {
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <div className="grid gap-3 md:grid-cols-2">
        <section aria-label="Trusted instructions" className="flex flex-col gap-1.5 rounded-xl border-2 border-emerald-400/70 bg-emerald-400/5 p-3">
          <p className="text-xs font-semibold text-emerald-300">TRUSTED · written by the application</p>
          <p className="text-sm leading-6 text-fg">{figure.instructions}</p>
        </section>
        <section aria-label="Untrusted document" className="flex flex-col gap-1.5 rounded-xl border-2 border-dashed border-amber-400/70 bg-amber-400/5 p-3">
          <p className="text-xs font-semibold text-amber-300">UNTRUSTED · data: {figure.document.title}</p>
          <p className="font-mono text-[13px] leading-6 break-words whitespace-pre-wrap text-fg">
            {figure.document.segments.map((s, i) =>
              s.hint ? (
                <span key={i} className="rounded bg-rose-400/20 px-0.5 text-rose-200 underline decoration-rose-400 decoration-wavy underline-offset-4" title={s.hint}>
                  {s.text}
                  <span className="sr-only"> (looks like an injected instruction: {s.hint})</span>
                </span>
              ) : (
                <span key={i}>{s.text}</span>
              ),
            )}
          </p>
          <p className="text-xs text-muted">Wavy underline: phrases a simple heuristic flags as injected instructions. The heuristic is a teaching aid, not a defence.</p>
        </section>
      </div>
      <details className="rounded-lg border border-line bg-canvas/40 px-3 py-2 text-sm">
        <summary className="cursor-pointer rounded text-blue-300 focus-visible:outline-2 focus-visible:outline-accent">Show the XML-delimited prompt (escaped)</summary>
        <pre className="mt-2 overflow-x-auto font-mono text-[12px] leading-5 whitespace-pre-wrap text-fg">{figure.xml}</pre>
      </details>
    </Frame>
  );
}

/** Vertical layout so the SVG stays readable on a 390 px screen. */
function Decomposition({ figure }: { figure: Extract<Figure, { kind: "decomposition" }> }) {
  const n = figure.steps.length;
  const multiTop = 196;
  const rowH = 46;
  const height = multiTop + 40 + n * rowH + 40;
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <svg viewBox={`0 0 360 ${height}`} role="img" aria-labelledby="fig-decomp-desc" className="mx-auto w-full max-w-md">
        <desc id="fig-decomp-desc">
          Conceptual diagram. Single call: one prompt lists all {n} steps and returns one response. Multi-call: one call per step ({figure.steps.join(", ")}), each followed by an application check, and each call receives the previous call&apos;s output.
        </desc>
        <defs>
          <marker id="fig-decomp-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 10 5 0 10z" className="fill-muted" />
          </marker>
        </defs>
        <text x="12" y="20" className="fill-fg text-[13px] font-semibold">Single call</text>
        <rect x="12" y="32" width="336" height="88" rx="10" className="fill-canvas stroke-sky-400" strokeWidth="1.5" />
        <text x="26" y="54" className="fill-sky-300 text-[12.5px] font-semibold">One prompt, numbered steps</text>
        {figure.steps.map((s, i) => (
          <text key={s} x={26 + (i % 3) * 108} y={76 + Math.floor(i / 3) * 20} className="fill-muted text-[12px]">
            {i + 1}. {s}
          </text>
        ))}
        <line x1="180" y1="122" x2="180" y2="146" stroke="currentColor" className="text-muted" markerEnd="url(#fig-decomp-arrow)" />
        <text x="180" y="164" textAnchor="middle" className="fill-fg text-[12.5px]">one response</text>
        <text x="12" y={multiTop} className="fill-fg text-[13px] font-semibold">Multi-call (prompt chaining)</text>
        {figure.steps.map((s, i) => {
          const y = multiTop + 14 + i * rowH;
          return (
            <g key={s}>
              <rect x="12" y={y} width="206" height="32" rx="8" className="fill-canvas stroke-violet-400" strokeWidth="1.5" />
              <text x="24" y={y + 21} className="fill-fg text-[12.5px]">
                Call {i + 1}: {s}
              </text>
              <rect x="246" y={y + 4} width="102" height="24" rx="6" className="fill-canvas stroke-emerald-400" strokeWidth="1.2" strokeDasharray="4 3" />
              <text x="297" y={y + 20} textAnchor="middle" className="fill-emerald-300 text-[11.5px]">check</text>
              <line x1="220" y1={y + 16} x2="243" y2={y + 16} stroke="currentColor" className="text-muted" markerEnd="url(#fig-decomp-arrow)" />
              {i < n - 1 && <line x1="115" y1={y + 34} x2="115" y2={y + rowH - 2} stroke="currentColor" className="text-muted" markerEnd="url(#fig-decomp-arrow)" />}
            </g>
          );
        })}
        <text x="180" y={multiTop + 14 + n * rowH + 18} textAnchor="middle" className="fill-fg text-[12.5px]">validated result</text>
      </svg>
    </Frame>
  );
}

function VerifyLoop({ figure }: { figure: Extract<Figure, { kind: "verifyLoop" }> }) {
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <svg viewBox="0 0 360 150" role="img" aria-labelledby="fig-verify-desc" className="mx-auto w-full max-w-md">
        <desc id="fig-verify-desc">
          Generate a candidate, validate it with code. If it passes, accept it. If it fails and fewer than {figure.maxAttempts} attempts have been made, send a correction request built from the errors and generate again; otherwise stop and report failure.
        </desc>
        <defs>
          <marker id="fig-verify-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 10 5 0 10z" className="fill-muted" />
          </marker>
        </defs>
        <rect x="10" y="20" width="100" height="40" rx="8" className="fill-canvas stroke-violet-400" strokeWidth="1.5" />
        <text x="60" y="45" textAnchor="middle" className="fill-fg text-[12.5px]">Generate</text>
        <line x1="112" y1="40" x2="140" y2="40" stroke="currentColor" className="text-muted" markerEnd="url(#fig-verify-arrow)" />
        <rect x="144" y="20" width="96" height="40" rx="8" className="fill-canvas stroke-emerald-400" strokeWidth="1.5" />
        <text x="192" y="45" textAnchor="middle" className="fill-fg text-[12.5px]">Validate</text>
        <line x1="242" y1="40" x2="270" y2="40" stroke="currentColor" className="text-muted" markerEnd="url(#fig-verify-arrow)" />
        <text x="256" y="32" textAnchor="middle" className="fill-emerald-300 text-[11px]">pass</text>
        <rect x="274" y="20" width="76" height="40" rx="8" className="fill-canvas stroke-emerald-400" strokeWidth="1.5" />
        <text x="312" y="45" textAnchor="middle" className="fill-emerald-300 text-[12.5px]">Accept</text>
        <path d="M192 62 V100 H60 V64" fill="none" stroke="currentColor" className="text-rose-400" strokeDasharray="5 3" markerEnd="url(#fig-verify-arrow)" />
        <text x="126" y="94" textAnchor="middle" className="fill-rose-300 text-[11.5px]">fail: correct and retry</text>
        <text x="126" y="120" textAnchor="middle" className="fill-muted text-[11.5px]">stop after {figure.maxAttempts} attempts</text>
      </svg>
      <ol className="flex flex-col gap-2" aria-label="Computed trace">
        {figure.attempts.map((a) => (
          <li key={a.number} className={`flex flex-col gap-1 rounded-lg border-l-4 px-3 py-2 ${a.status === "accepted" ? "border-emerald-400 bg-emerald-400/10" : "border-rose-400 bg-rose-400/5"}`}>
            <span className={`text-xs font-semibold ${a.status === "accepted" ? "text-emerald-300" : "text-rose-300"}`}>
              Attempt {a.number}: {a.status === "accepted" ? "✓ accepted" : "✗ rejected"} <span className="font-normal text-muted">(hand-written candidate)</span>
            </span>
            <code className="font-mono text-[13px] break-words whitespace-pre-wrap text-fg">{a.candidate}</code>
            {a.errors.length > 0 && (
              <ul className="list-disc pl-5 text-sm leading-6 text-muted">
                {a.errors.map((e) => (
                  <li key={e}>{e}</li>
                ))}
              </ul>
            )}
          </li>
        ))}
      </ol>
      <p className="text-sm text-muted">
        Outcome: <span className="font-medium text-fg">{figure.outcome}</span>
      </p>
    </Frame>
  );
}

function PromptVariants({ figure }: { figure: Extract<Figure, { kind: "promptVariants" }> }) {
  const cols = figure.variants.length >= 3 ? "lg:grid-cols-3" : "md:grid-cols-2";
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <ol className={`grid gap-3 ${cols}`}>
        {figure.variants.map((v) => (
          <li key={v.label} className="flex min-w-0 flex-col gap-2 rounded-xl border border-line bg-canvas/40 p-3">
            <span className="font-medium text-fg">{v.label}</span>
            <span className="font-mono text-xs text-muted">
              {v.characters} characters · {v.requests}
            </span>
            <pre tabIndex={0} aria-label={`Prompt: ${v.label}`} className="max-h-72 overflow-auto rounded-lg bg-canvas p-2 font-mono text-[12px] leading-5 whitespace-pre-wrap text-fg focus-visible:outline-2 focus-visible:outline-accent">
              {v.prompt}
            </pre>
          </li>
        ))}
      </ol>
      <div className="flex flex-col gap-1">
        <h4 className="text-sm font-medium text-fg">What changed</h4>
        <ul className="list-disc pl-5 text-sm leading-6 text-muted">
          {figure.changes.map((c) => (
            <li key={c}>
              <RichText text={c} />
            </li>
          ))}
        </ul>
      </div>
    </Frame>
  );
}

/** Not a figure: a compact grid of four short lists that closes a technique section. */
function Profile({ figure }: { figure: Extract<Figure, { kind: "profile" }> }) {
  const groups = [
    { title: "Advantages", items: figure.advantages, tone: "border-emerald-400/60" },
    { title: "Limitations", items: figure.limitations, tone: "border-amber-400/60" },
    { title: "Use it for", items: figure.useCases, tone: "border-sky-400/60" },
    { title: "Common mistakes", items: figure.mistakes, tone: "border-rose-400/60" },
  ];
  return (
    <section aria-label={`${figure.technique} at a glance`} className="grid gap-3 sm:grid-cols-2">
      {groups.map((g) => (
        <div key={g.title} className={`flex min-w-0 flex-col gap-1.5 rounded-2xl border-l-4 bg-surface p-4 ${g.tone}`}>
          <h4 className="text-sm font-medium text-fg">{g.title}</h4>
          <ul className="list-disc pl-5 text-sm leading-6 text-muted">
            {g.items.map((item) => (
              <li key={item}>
                <RichText text={item} />
              </li>
            ))}
          </ul>
        </div>
      ))}
    </section>
  );
}

function TechniqueMap({ figure }: { figure: Extract<Figure, { kind: "techniqueMap" }> }) {
  const tones = ["border-sky-400/70", "border-violet-400/70", "border-emerald-400/70"];
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <ol className="grid gap-3 lg:grid-cols-3">
        {figure.zones.map((zone, i) => (
          <li key={zone.title} className={`flex min-w-0 flex-col gap-2 rounded-xl border-2 bg-canvas/40 p-3 ${tones[i % tones.length] ?? ""}`}>
            <h4 className="font-medium text-fg">{zone.title}</h4>
            <ul className="flex flex-wrap gap-1.5">
              {zone.techniques.map((t) => (
                <li key={t} className="rounded-md border border-line px-2 py-0.5 text-xs text-fg">
                  {t}
                </li>
              ))}
            </ul>
            <p className="mt-auto text-sm leading-6 text-muted">{zone.cost}</p>
          </li>
        ))}
      </ol>
    </Frame>
  );
}

function DecisionRules({ figure }: { figure: Extract<Figure, { kind: "decisionRules" }> }) {
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="flex min-w-0 flex-col gap-2">
          <h4 className="text-sm font-medium text-fg">Rules, in order</h4>
          <ol className="flex flex-col gap-1.5">
            {figure.rules.map((r) => (
              <li key={r.number} className="rounded-lg border-l-4 border-sky-400 bg-sky-400/5 px-3 py-1.5 text-sm break-words text-fg">
                <span className="font-mono text-xs text-sky-300">{r.number}.</span> {r.text}
              </li>
            ))}
            <li className="rounded-lg border-l-4 border-dashed border-line px-3 py-1.5 text-sm text-muted">
              Otherwise: <span className="font-mono text-fg">{figure.fallback}</span>
            </li>
          </ol>
        </div>
        <div className="flex min-w-0 flex-col gap-2">
          <h4 className="text-sm font-medium text-fg">Decisions computed by code</h4>
          <ul className="flex flex-col gap-1.5">
            {figure.decisions.map((d) => (
              <li key={d.input} className="flex flex-col gap-0.5 rounded-lg border border-line bg-canvas/40 px-3 py-1.5">
                <span className="text-sm break-words text-fg">{d.input}</span>
                <span className="text-xs text-muted">
                  → <span className="font-mono text-emerald-300">{d.label}</span> by {d.decidedBy}
                </span>
              </li>
            ))}
          </ul>
        </div>
      </div>
      {figure.issue && (
        <p className="rounded-lg border-l-4 border-amber-400 bg-amber-400/5 px-3 py-2 text-sm text-fg">
          <span className="font-semibold text-amber-300">Rule check: </span>
          {figure.issue}
        </p>
      )}
    </Frame>
  );
}

function ExampleBias({ figure }: { figure: Extract<Figure, { kind: "exampleBias" }> }) {
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <div className="grid gap-4 md:grid-cols-2">
        {figure.sets.map((set) => {
          const max = Math.max(1, ...set.counts);
          return (
            <div key={set.title} className="flex min-w-0 flex-col gap-2">
              <h4 className="text-sm font-medium text-fg">{set.title}</h4>
              <dl className="flex flex-col gap-1.5">
                {figure.labels.map((label, i) => {
                  const count = set.counts[i] ?? 0;
                  return (
                    <div key={label} className="grid grid-cols-[8.5rem_minmax(0,1fr)_1.5rem] items-center gap-2">
                      <dt className="font-mono text-xs text-muted">{label}</dt>
                      <dd className="h-3 rounded-sm bg-canvas" aria-hidden="true">
                        <div className={`h-3 rounded-sm ${count === 0 ? "" : "bg-violet-400/80"}`} style={{ width: `${(count / max) * 100}%` }} />
                      </dd>
                      <dd className="text-right font-mono text-xs text-fg">{count}</dd>
                    </div>
                  );
                })}
              </dl>
              <p className="text-xs text-muted">
                {set.total} examples · the last one is <span className="font-mono text-fg">{set.lastLabel}</span> · {set.counts.filter((c) => c === 0).length} labels never shown
              </p>
            </div>
          );
        })}
      </div>
    </Frame>
  );
}

function SelfConsistency({ figure }: { figure: Extract<Figure, { kind: "selfConsistency" }> }) {
  return (
    <Frame caption={figure.caption} note={figure.note}>
      {figure.scenarios.map((sc) => {
        const max = Math.max(1, ...sc.tallies.map((t) => t.count));
        return (
          <section key={sc.title} aria-label={sc.title} className="flex flex-col gap-3 rounded-xl border border-line bg-canvas/40 p-3">
            <h4 className="font-medium text-fg">{sc.title}</h4>
            <ol className="grid gap-2 md:grid-cols-2">
              {sc.samples.map((smp) => (
                <li key={smp.id} className="flex min-w-0 flex-col gap-1 rounded-lg bg-canvas p-2">
                  <span className="text-xs font-semibold text-muted">
                    Sample {smp.id} <span className="font-normal">(hand-written)</span>
                  </span>
                  <code className="font-mono text-[12px] leading-5 break-words whitespace-pre-wrap text-fg">{smp.response}</code>
                  <span className="text-xs text-muted">
                    Extracted: <span className="font-mono text-fg">{smp.extracted}</span> · {smp.checks}
                  </span>
                </li>
              ))}
            </ol>
            <dl className="flex flex-col gap-1.5" aria-label="Vote">
              {sc.tallies.map((t) => (
                <div key={t.answer} className="grid grid-cols-[4rem_minmax(0,1fr)_3.5rem] items-center gap-2">
                  <dt className="font-mono text-xs text-fg">{t.answer}</dt>
                  <dd className="h-3 rounded-sm bg-canvas" aria-hidden="true">
                    <div className="h-3 rounded-sm bg-sky-400/80" style={{ width: `${(t.count / max) * 100}%` }} />
                  </dd>
                  <dd className="text-right font-mono text-xs text-muted">
                    {t.count} of {sc.total}
                  </dd>
                </div>
              ))}
            </dl>
            <p className="text-sm text-fg">{sc.verdict}</p>
          </section>
        );
      })}
    </Frame>
  );
}

function CalculationCheck({ figure }: { figure: Extract<Figure, { kind: "calculationCheck" }> }) {
  const tone = { correct: "border-emerald-400 bg-emerald-400/5", wrong: "border-rose-400 bg-rose-400/10", unreadable: "border-amber-400 bg-amber-400/5", "not-checked": "border-line border-dashed" } as const;
  const mark = { correct: "✓ correct", wrong: "✗ wrong", unreadable: "? unreadable", "not-checked": "– not checked" } as const;
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <ol className="flex flex-col gap-1.5">
        {figure.lines.map((l, i) => (
          <li key={i} className={`flex flex-col gap-0.5 rounded-lg border-l-4 px-3 py-1.5 sm:flex-row sm:items-baseline sm:justify-between sm:gap-4 ${tone[l.status]}`}>
            <code className="font-mono text-[13px] break-words text-fg">{l.text}</code>
            <span className="shrink-0 text-xs text-muted">
              <span className="font-semibold text-fg">{mark[l.status]}</span> · {l.detail}
            </span>
          </li>
        ))}
      </ol>
    </Frame>
  );
}

function ChainPatterns({ figure }: { figure: Extract<Figure, { kind: "chainPatterns" }> }) {
  const { comparison: c } = figure;
  const scale = 300 / Math.max(1, c.sequentialMs);
  let x = 0;
  const seqBars = [...c.calls, { label: "Combine", ms: c.combineMs }].map((b) => {
    const bar = { ...b, x: 40 + x * scale, w: b.ms * scale };
    x += b.ms;
    return bar;
  });
  const parallelEnd = Math.max(0, ...c.calls.map((b) => b.ms));
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <ul className="grid gap-3 md:grid-cols-2">
        {figure.patterns.map((p) => (
          <li key={p.id} className="flex min-w-0 flex-col gap-2 rounded-xl border border-line bg-canvas/40 p-3">
            <h4 className="font-medium text-fg">{p.label}</h4>
            <p className="text-sm leading-6 text-muted">{p.description}</p>
            <ol className="flex flex-col gap-1">
              {p.stages.map((stage, i) => (
                <li key={i} className="rounded-md border-l-2 border-violet-400 bg-violet-400/5 px-2 py-1 text-xs break-words text-fg">
                  {stage}
                </li>
              ))}
            </ol>
            <p className="font-mono text-xs text-muted">
              Model calls: <span className="text-fg">{p.calls}</span> · Hypothetical time: <span className="text-fg">{p.latency}</span>
            </p>
          </li>
        ))}
      </ul>
      <div className="flex flex-col gap-2">
        <h4 className="text-sm font-medium text-fg">Sequential versus parallel, same four calls (hypothetical durations)</h4>
        <svg viewBox="0 0 360 150" role="img" aria-labelledby="fig-chain-latency-desc" className="w-full max-w-xl">
          <desc id="fig-chain-latency-desc">
            Hypothetical timeline. Sequential: {c.calls.map((b) => `${b.label} ${b.ms} ms`).join(", ")}, then Combine {c.combineMs} ms, one after another: {c.sequentialMs} ms in total. Parallel: the three summaries start together and the slowest takes {parallelEnd} ms, then Combine: {c.parallelMs} ms in total. Both make the same number of calls.
          </desc>
          <text x="0" y="14" className="fill-fg text-[11px] font-semibold">Sequential · {c.sequentialMs} ms</text>
          {seqBars.map((b, i) => (
            <g key={b.label}>
              <rect x={b.x} y="22" width={Math.max(1, b.w - 2)} height="18" rx="3" className={i === seqBars.length - 1 ? "fill-emerald-400/70" : "fill-violet-400/70"} />
            </g>
          ))}
          <text x="0" y="66" className="fill-fg text-[11px] font-semibold">Parallel · {c.parallelMs} ms</text>
          {c.calls.map((b, i) => (
            <rect key={b.label} x="40" y={74 + i * 14} width={Math.max(1, b.ms * scale - 2)} height="11" rx="3" className="fill-violet-400/70" />
          ))}
          <rect x={40 + parallelEnd * scale} y="74" width={Math.max(1, c.combineMs * scale - 2)} height="39" rx="3" className="fill-emerald-400/70" />
          <line x1="40" y1="124" x2="340" y2="124" stroke="currentColor" className="text-line" />
          <text x="40" y="141" className="fill-muted text-[11px]">0 ms</text>
          <text x="340" y="141" textAnchor="end" className="fill-muted text-[11px]">{c.sequentialMs} ms</text>
        </svg>
        <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
          <li>
            <span aria-hidden="true" className="mr-1 inline-block h-2.5 w-2.5 rounded-sm bg-violet-400/70" />
            Summaries: {c.calls.map((b) => `${b.label.replace(/^Summarise /, "")} ${b.ms} ms`).join(", ")}
          </li>
          <li>
            <span aria-hidden="true" className="mr-1 inline-block h-2.5 w-2.5 rounded-sm bg-emerald-400/70" />
            Combine {c.combineMs} ms
          </li>
        </ul>
      </div>
    </Frame>
  );
}

function CotVsChain({ figure }: { figure: Extract<Figure, { kind: "cotVsChain" }> }) {
  const rowH = 52;
  const chainTop = 180;
  const height = chainTop + 20 + figure.chainSteps.length * rowH + 10;
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <svg viewBox={`0 0 360 ${height}`} role="img" aria-labelledby="fig-cot-chain-desc" className="mx-auto w-full max-w-md">
        <desc id="fig-cot-chain-desc">
          Chain-of-thought: one request returns working and answer together ({figure.cotLines.join("; ")}), checked only afterwards. Prompt chain: {figure.chainSteps.map((s) => `${s.label}, checked for ${s.check}`).join("; then ")}.
        </desc>
        <defs>
          <marker id="fig-cot-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 10 5 0 10z" className="fill-muted" />
          </marker>
        </defs>
        <text x="12" y="18" className="fill-fg text-[13px] font-semibold">Chain-of-thought: 1 request</text>
        <rect x="12" y="28" width="336" height={22 + figure.cotLines.length * 20} rx="10" className="fill-canvas stroke-sky-400" strokeWidth="1.5" />
        {figure.cotLines.map((line, i) => (
          <text key={line} x="26" y={50 + i * 20} className="fill-fg font-mono text-[11.5px]">
            {line}
          </text>
        ))}
        <line x1="180" y1={52 + figure.cotLines.length * 20} x2="180" y2={70 + figure.cotLines.length * 20} stroke="currentColor" className="text-muted" markerEnd="url(#fig-cot-arrow)" />
        <text x="180" y={86 + figure.cotLines.length * 20} textAnchor="middle" className="fill-muted text-[11.5px]">one response · check afterwards</text>
        <text x="12" y={chainTop} className="fill-fg text-[13px] font-semibold">Prompt chain: several steps</text>
        {figure.chainSteps.map((s, i) => {
          const y = chainTop + 12 + i * rowH;
          const isCode = s.label.startsWith("Code");
          return (
            <g key={s.label}>
              <rect x="12" y={y} width="336" height="36" rx="8" className={`fill-canvas ${isCode ? "stroke-emerald-400" : "stroke-violet-400"}`} strokeWidth="1.5" strokeDasharray={isCode ? "5 3" : undefined} />
              <text x="24" y={y + 15} className="fill-fg text-[11.5px]">{s.label}</text>
              <text x="24" y={y + 29} className="fill-emerald-300 text-[10.5px]">check: {s.check}</text>
              {i < figure.chainSteps.length - 1 && <line x1="180" y1={y + 37} x2="180" y2={y + rowH - 1} stroke="currentColor" className="text-muted" markerEnd="url(#fig-cot-arrow)" />}
            </g>
          );
        })}
      </svg>
    </Frame>
  );
}

function WorkflowVsAgent({ figure }: { figure: Extract<Figure, { kind: "workflowVsAgent" }> }) {
  const rowH = 34;
  const agentTop = 40 + figure.workflow.length * rowH + 30;
  return (
    <Frame caption={figure.caption} note={figure.note}>
      <svg viewBox={`0 0 360 ${agentTop + 170}`} role="img" aria-labelledby="fig-agent-desc" className="mx-auto w-full max-w-md">
        <desc id="fig-agent-desc">
          Predefined workflow, a fixed path in code: {figure.workflow.join(", then ")}. Agent loop: the model chooses the next action from tools ({figure.agentTools.join(", ")}), observes the result, and repeats until it finishes or reaches {figure.maxSteps} steps.
        </desc>
        <defs>
          <marker id="fig-agent-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 10 5 0 10z" className="fill-muted" />
          </marker>
        </defs>
        <text x="12" y="18" className="fill-fg text-[13px] font-semibold">Predefined workflow: code fixes the path</text>
        {figure.workflow.map((step, i) => {
          const y = 30 + i * rowH;
          const isCode = step.includes("(code)");
          return (
            <g key={step}>
              <rect x="60" y={y} width="240" height="24" rx="6" className={`fill-canvas ${isCode ? "stroke-emerald-400" : "stroke-violet-400"}`} strokeWidth="1.4" strokeDasharray={isCode ? "5 3" : undefined} />
              <text x="180" y={y + 16} textAnchor="middle" className="fill-fg text-[11.5px]">{step}</text>
              {i < figure.workflow.length - 1 && <line x1="180" y1={y + 25} x2="180" y2={y + rowH - 1} stroke="currentColor" className="text-muted" markerEnd="url(#fig-agent-arrow)" />}
            </g>
          );
        })}
        <text x="12" y={agentTop} className="fill-fg text-[13px] font-semibold">Agent loop: the model picks the next action</text>
        <rect x="110" y={agentTop + 14} width="140" height="30" rx="8" className="fill-canvas stroke-sky-400" strokeWidth="1.5" />
        <text x="180" y={agentTop + 34} textAnchor="middle" className="fill-fg text-[11.5px]">Model chooses action</text>
        <line x1="180" y1={agentTop + 45} x2="180" y2={agentTop + 70} stroke="currentColor" className="text-muted" markerEnd="url(#fig-agent-arrow)" />
        <rect x="40" y={agentTop + 74} width="280" height="30" rx="8" className="fill-canvas stroke-amber-400" strokeWidth="1.5" />
        <text x="180" y={agentTop + 94} textAnchor="middle" className="fill-fg text-[11px]">Tool: {figure.agentTools.join(" | ")}</text>
        <path d={`M320 ${agentTop + 89} H344 V${agentTop + 29} H253`} fill="none" stroke="currentColor" className="text-muted" markerEnd="url(#fig-agent-arrow)" />
        <text x="350" y={agentTop + 64} textAnchor="end" className="fill-muted text-[11px]" transform={`rotate(-90 350 ${agentTop + 64})`}>observe result</text>
        <text x="180" y={agentTop + 128} textAnchor="middle" className="fill-muted text-[11px]">Stops when done, or after {figure.maxSteps} steps (an application limit)</text>
        <text x="180" y={agentTop + 146} textAnchor="middle" className="fill-muted text-[11px]">The path can differ on every run</text>
      </svg>
    </Frame>
  );
}

export function PromptingFigure({ figure }: { figure: Figure }) {
  switch (figure.kind) {
    case "anatomy":
      return <Anatomy figure={figure} />;
    case "ablation":
      return <Ablation figure={figure} />;
    case "guarantees":
      return <Guarantees figure={figure} />;
    case "stringVsMessages":
      return <StringVsMessages figure={figure} />;
    case "conversation":
      return <Conversation figure={figure} />;
    case "requestGrowth":
      return <RequestGrowth figure={figure} />;
    case "statefulness":
      return <Statefulness figure={figure} />;
    case "priorityTrust":
      return <PriorityTrust figure={figure} />;
    case "shotSpectrum":
      return <ShotSpectrum figure={figure} />;
    case "personaPlacement":
      return <PersonaPlacement figure={figure} />;
    case "contrastive":
      return <Contrastive figure={figure} />;
    case "trustZones":
      return <TrustZones figure={figure} />;
    case "decomposition":
      return <Decomposition figure={figure} />;
    case "verifyLoop":
      return <VerifyLoop figure={figure} />;
    case "promptVariants":
      return <PromptVariants figure={figure} />;
    case "profile":
      return <Profile figure={figure} />;
    case "techniqueMap":
      return <TechniqueMap figure={figure} />;
    case "decisionRules":
      return <DecisionRules figure={figure} />;
    case "exampleBias":
      return <ExampleBias figure={figure} />;
    case "selfConsistency":
      return <SelfConsistency figure={figure} />;
    case "calculationCheck":
      return <CalculationCheck figure={figure} />;
    case "chainPatterns":
      return <ChainPatterns figure={figure} />;
    case "cotVsChain":
      return <CotVsChain figure={figure} />;
    case "workflowVsAgent":
      return <WorkflowVsAgent figure={figure} />;
  }
}
