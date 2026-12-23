"use client";

import { useEffect, useRef, type ReactNode } from "react";
import { CopyButton } from "@/components/implement/shared/CopyButton";
import type { TextStats } from "@/lib/prompting/prompt-builder";

/** Small building blocks shared by the Prompting Techniques explorers. */

export const fieldClass =
  "field-sizing-content min-h-10 w-full resize-y rounded-lg border border-line bg-canvas px-3 py-2 text-sm leading-6 text-fg placeholder:text-muted/70 focus-visible:outline-2 focus-visible:outline-accent";
export const buttonClass =
  "rounded-md border border-line px-2 py-1 text-xs text-fg hover:bg-surface focus-visible:outline-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-40";

export function Panel({ title, children, className = "" }: { title: string; children: ReactNode; className?: string }) {
  return (
    <section className={`flex min-w-0 flex-col gap-3 rounded-2xl bg-surface p-4 sm:p-5 ${className}`}>
      <h4 className="text-sm font-semibold text-fg">{title}</h4>
      {children}
    </section>
  );
}

/** The exact text of a prompt, with Copy and a code-point count. */
export function PromptPreview({ label, text, stats, tone = "border-line" }: { label: string; text: string; stats: TextStats; tone?: string }) {
  return (
    <div className={`flex min-w-0 flex-col overflow-hidden rounded-xl border bg-canvas ${tone}`}>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-3 py-1.5">
        <span className="text-xs font-medium text-fg">{label}</span>
        <span className="flex items-center gap-2">
          <span className="font-mono text-xs text-muted">
            {stats.characters} characters · {stats.lines} lines
          </span>
          <CopyButton text={text} label={`Copy ${label}`} />
        </span>
      </div>
      <pre tabIndex={0} aria-label={label} className="max-h-96 overflow-auto p-3 font-mono text-[12.5px] leading-5 whitespace-pre-wrap text-fg focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent">
        {text === "" ? <span className="text-muted">(empty)</span> : text}
      </pre>
    </div>
  );
}

export function IssueList({ issues, label }: { issues: readonly { severity: "error" | "warning"; message: string }[]; label: string }) {
  if (issues.length === 0) return <p className="text-xs text-emerald-300">✓ No problems found by the checks.</p>;
  return (
    <ul className="flex flex-col gap-1.5" aria-label={label}>
      {issues.map((issue, i) => (
        <li key={i} className={`rounded-lg border-l-2 px-3 py-1.5 text-sm ${issue.severity === "error" ? "border-rose-400 bg-rose-400/5" : "border-amber-400 bg-amber-400/5"}`}>
          <span className={issue.severity === "error" ? "font-medium text-rose-300" : "font-medium text-amber-300"}>{issue.severity === "error" ? "Error: " : "Warning: "}</span>
          <span className="text-fg">{issue.message}</span>
        </li>
      ))}
    </ul>
  );
}

export function LiveRegion({ text }: { text: string }) {
  return (
    <p className="sr-only" aria-live="polite">
      {text}
    </p>
  );
}

/** Radio buttons drawn as segmented choices; native radios keep keyboard behaviour. */
export function Choice<T extends string>({ legend, name, value, options, onChange }: { legend: string; name: string; value: T; options: readonly { id: T; label: string }[]; onChange: (id: T) => void }) {
  return (
    <fieldset className="flex flex-col gap-1.5">
      <legend className="mb-1 text-xs font-medium text-muted">{legend}</legend>
      <div className="flex flex-wrap gap-2">
        {options.map((o) => (
          <label
            key={o.id}
            className={`flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-1.5 text-sm has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent ${value === o.id ? "border-accent bg-accent/10 text-fg" : "border-line text-muted hover:bg-canvas"}`}
          >
            <input type="radio" name={name} checked={value === o.id} onChange={() => onChange(o.id)} className="size-4 accent-accent focus-visible:outline-none" />
            {o.label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

// #region use-focus-after-change
/**
 * Keeps keyboard focus on a sensible control after a list changes. Call `request(key)` before
 * dispatching; after React commits, the element registered under that key is focused. If it is a
 * disabled button (an Up button that reached the top), the fallback key is focused instead.
 */
export function useFocusAfterChange() {
  const elements = useRef<Record<string, HTMLElement | null>>({});
  const pending = useRef<{ key: string; fallback?: string } | null>(null);
  useEffect(() => {
    const target = pending.current;
    if (!target) return;
    pending.current = null;
    const element = elements.current[target.key];
    if (element instanceof HTMLButtonElement && element.disabled && target.fallback) elements.current[target.fallback]?.focus();
    else element?.focus();
  });
  return {
    register: (key: string) => (element: HTMLElement | null) => {
      elements.current[key] = element;
    },
    request: (key: string, fallback?: string) => {
      pending.current = fallback === undefined ? { key } : { key, fallback };
    },
  };
}
// #endregion

/** Up, Down and Remove for one list item, with names that say exactly what will happen. */
export function ItemControls({
  noun,
  index,
  count,
  id,
  focus,
  onMove,
  onRemove,
}: {
  noun: string;
  index: number;
  count: number;
  id: string;
  focus: ReturnType<typeof useFocusAfterChange>;
  onMove: (direction: -1 | 1) => void;
  onRemove: () => void;
}) {
  const n = index + 1;
  return (
    <span className="ml-auto flex gap-1">
      <button type="button" ref={focus.register(`${id}:up`)} disabled={index === 0} onClick={() => onMove(-1)} aria-label={`Move ${noun} ${n} up to position ${n - 1}`} className={buttonClass}>
        ↑ Up
      </button>
      <button type="button" ref={focus.register(`${id}:down`)} disabled={index === count - 1} onClick={() => onMove(1)} aria-label={`Move ${noun} ${n} down to position ${n + 1}`} className={buttonClass}>
        ↓ Down
      </button>
      <button type="button" onClick={onRemove} aria-label={`Remove ${noun} ${n}`} className={`${buttonClass} text-rose-300`}>
        Remove
      </button>
    </span>
  );
}

/** Links to the parts of one explorer, kept in the URL hash ("explorer.part") so each part can be linked to. */
export function PartNav({ explorer, parts, current, label }: { explorer: string; parts: readonly { readonly id: string; readonly label: string }[]; current: string; label: string }) {
  return (
    <nav aria-label={label}>
      <ul className="flex flex-wrap gap-1.5">
        {parts.map((p) => {
          const active = p.id === current;
          return (
            <li key={p.id}>
              <a
                href={`#${explorer}.${p.id}`}
                aria-current={active ? "true" : undefined}
                className={`block rounded-lg border px-3 py-1.5 text-sm focus-visible:outline-2 focus-visible:outline-accent ${active ? "border-accent bg-accent/10 text-fg" : "border-line text-muted hover:bg-canvas hover:text-fg"}`}
              >
                {p.label}
              </a>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}

/** A visible label for content written by hand to stand in for model output. */
export function HandWritten({ children = "Hand-written illustration, not a model response" }: { children?: ReactNode }) {
  return <span className="rounded border border-dashed border-amber-400/70 px-1.5 py-0.5 text-[11px] text-amber-300">{children}</span>;
}

/** A visible label for values computed by application code in the browser. */
export function Computed({ children = "Computed by application code" }: { children?: ReactNode }) {
  return <span className="rounded border border-emerald-400/70 px-1.5 py-0.5 text-[11px] text-emerald-300">{children}</span>;
}
