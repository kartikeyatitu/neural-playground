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
  }
}
