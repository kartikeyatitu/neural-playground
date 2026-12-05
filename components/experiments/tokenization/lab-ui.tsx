import { showWhitespace } from "@/lib/tokenization/unicode";
import type { ReactNode } from "react";

/** Button styles shared across the lab. */
export const BUTTON = {
  primary:
    "inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-3.5 py-2 text-sm font-medium text-white hover:bg-blue-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-blue-600",
  secondary:
    "inline-flex items-center justify-center gap-2 rounded-lg border border-line px-3 py-2 text-sm font-medium text-fg hover:bg-canvas focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-transparent",
  ghost:
    "inline-flex items-center justify-center gap-2 rounded-lg px-2.5 py-1.5 text-sm font-medium text-muted hover:bg-canvas hover:text-fg focus-visible:outline-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-transparent disabled:hover:text-muted",
} as const;

/** Selectable pill (presets, chunk pickers, filters). Pair with aria-pressed. */
export function pillClass(selected: boolean): string {
  return `rounded-lg border px-3 py-1.5 text-sm font-medium focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
    selected ? "border-accent bg-accent/10 text-fg" : "border-line text-muted hover:bg-canvas hover:text-fg"
  }`;
}

export function SubHeading({ children, id }: { children: ReactNode; id?: string }) {
  return (
    <h4 id={id} className="text-sm font-medium text-fg">
      {children}
    </h4>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center gap-1 rounded-xl border border-dashed border-line px-4 py-8 text-center">
      <p className="text-sm font-medium text-fg">{title}</p>
      {children && <p className="max-w-md text-sm text-muted">{children}</p>}
    </div>
  );
}

export interface Stat {
  label: string;
  value: ReactNode;
  hint?: string;
}

/** A row of labelled numbers. */
export function StatList({ stats, label }: { stats: readonly Stat[]; label: string }) {
  return (
    <dl aria-label={label} className="grid grid-cols-2 gap-2 sm:grid-cols-4">
      {stats.map((stat) => (
        <div key={stat.label} className="flex flex-col gap-0.5 rounded-xl border border-line bg-canvas px-3 py-2">
          <dt className="text-xs text-muted">{stat.label}</dt>
          <dd className="font-mono text-lg font-semibold text-fg tabular-nums">{stat.value}</dd>
          {stat.hint && <dd className="text-xs text-muted">{stat.hint}</dd>}
        </div>
      ))}
    </dl>
  );
}

/** Explanatory aside inside a panel: what to notice. */
export function Insight({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1 rounded-xl border-l-2 border-accent bg-canvas/60 px-4 py-3">
      <p className="text-sm font-medium text-fg">{title}</p>
      <div className="text-sm leading-6 text-muted">{children}</div>
    </div>
  );
}

/** Text in a monospace box with whitespace made visible by the caller. */
export function CodeText({ children }: { children: ReactNode }) {
  return (
    <span className="inline-block max-w-full rounded-md border border-line bg-canvas px-2 py-0.5 font-mono text-sm break-all whitespace-pre-wrap text-fg">
      {children}
    </span>
  );
}

/** Non-interactive chip for symbols, chunks and pieces. Whitespace is made visible. */
export function PlainChip({ text, tone = "neutral" }: { text: string; tone?: "neutral" | "accent" | "unknown" | "muted" }) {
  const tones = {
    neutral: "border-line bg-canvas text-fg",
    accent: "border-accent bg-accent/15 text-fg",
    unknown: "border-dashed border-amber-300/70 text-amber-200",
    muted: "border-line text-muted",
  } as const;
  return (
    <span className={`inline-block rounded-md border px-1.5 py-0.5 font-mono text-sm whitespace-pre ${tones[tone]}`}>
      {showWhitespace(text)}
    </span>
  );
}
