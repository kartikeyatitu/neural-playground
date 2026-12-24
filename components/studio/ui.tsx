"use client";

import { useRef, type KeyboardEvent, type ReactNode } from "react";

/** Building blocks of the Prompt Studio, styled with the existing design tokens. */

export const controlClass =
  "min-h-10 w-full rounded-lg border border-line bg-canvas px-3 py-2 text-sm text-fg focus-visible:outline-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-60 aria-[invalid=true]:border-rose-400";
export const secondaryButtonClass =
  "inline-flex min-h-10 items-center justify-center rounded-lg border border-line bg-surface px-4 text-sm font-medium text-fg hover:bg-line focus-visible:outline-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-50";
export const primaryButtonClass =
  "inline-flex min-h-10 items-center justify-center rounded-lg bg-accent px-4 text-sm font-semibold text-white hover:bg-blue-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-50";
/** Small text buttons on message cards, still 40 px tall for touch. */
export const itemButtonClass =
  "inline-flex min-h-10 min-w-10 items-center justify-center rounded-md px-2 text-xs text-muted hover:bg-surface hover:text-fg focus-visible:outline-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-40";

export function StudioPanel({ title, description, children, className = "", headingId }: { title: string; description?: string; children: ReactNode; className?: string; headingId?: string }) {
  return (
    <section aria-labelledby={headingId} className={`flex min-w-0 flex-col gap-4 rounded-2xl border border-line bg-content p-4 sm:p-5 ${className}`}>
      <div className="flex flex-col gap-1">
        {/* tabIndex -1: a focus target when a layout change hides the focused control (mobile Run). */}
        <h2 id={headingId} tabIndex={-1} className="text-lg font-semibold text-fg focus-visible:outline-2 focus-visible:outline-accent">
          {title}
        </h2>
        {description && <p className="text-xs text-muted">{description}</p>}
      </div>
      {children}
    </section>
  );
}

export interface TabItem<T extends string> {
  readonly id: T;
  readonly label: string;
}

/**
 * The WAI-ARIA tabs pattern: one Tab stop for the list (roving tabindex), arrow keys, Home and End
 * move between tabs and select them. Panels use `tabPanelProps` for their id and label.
 */
export function Tabs<T extends string>({ label, tabs, selected, onSelect, idPrefix, variant = "underline", className = "" }: { label: string; tabs: readonly TabItem<T>[]; selected: T; onSelect: (id: T) => void; idPrefix: string; variant?: "underline" | "segmented"; className?: string }) {
  const refs = useRef<Record<string, HTMLButtonElement | null>>({});
  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    const last = tabs.length - 1;
    const next = event.key === "ArrowRight" ? (index === last ? 0 : index + 1) : event.key === "ArrowLeft" ? (index === 0 ? last : index - 1) : event.key === "Home" ? 0 : event.key === "End" ? last : null;
    if (next === null) return;
    event.preventDefault();
    const tab = tabs[next];
    if (!tab) return;
    onSelect(tab.id);
    refs.current[tab.id]?.focus();
  };
  return (
    <div role="tablist" aria-label={label} className={`flex ${variant === "segmented" ? "gap-2" : "gap-1 border-b border-line"} ${className}`}>
      {tabs.map((tab, index) => {
        const active = tab.id === selected;
        const style =
          variant === "segmented"
            ? `flex-1 rounded-lg border px-3 text-sm font-medium ${active ? "border-accent bg-accent text-white" : "border-line bg-surface text-fg hover:bg-line"}`
            : `-mb-px border-b-2 px-3 text-sm ${active ? "border-accent font-medium text-blue-300" : "border-transparent text-muted hover:text-fg"}`;
        return (
          <button
            key={tab.id}
            ref={(el) => {
              refs.current[tab.id] = el;
            }}
            type="button"
            role="tab"
            id={`${idPrefix}-tab-${tab.id}`}
            aria-selected={active}
            aria-controls={`${idPrefix}-panel-${tab.id}`}
            tabIndex={active ? 0 : -1}
            onClick={() => onSelect(tab.id)}
            onKeyDown={(event) => onKeyDown(event, index)}
            className={`min-h-10 focus-visible:outline-2 focus-visible:outline-accent ${style}`}
          >
            {tab.label}
          </button>
        );
      })}
    </div>
  );
}

export const tabPanelProps = (idPrefix: string, id: string) => ({ role: "tabpanel" as const, id: `${idPrefix}-panel-${id}`, "aria-labelledby": `${idPrefix}-tab-${id}` });

/** A label/value row for execution details. Unavailable values are shown as "—" with a reason. */
export function DetailRow({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="grid grid-cols-[minmax(0,9rem)_1fr] gap-3 py-1 font-mono text-xs">
      <dt className="text-muted">{label}</dt>
      <dd className="min-w-0 break-words text-fg">
        {value}
        {note && <span className="block font-sans text-[11px] text-muted">{note}</span>}
      </dd>
    </div>
  );
}
