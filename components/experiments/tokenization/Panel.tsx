import type { ReactNode } from "react";

interface PanelProps {
  title: string;
  /** Unique ID for the heading; the section is labelled by it. */
  headingId: string;
  /** Optional element next to the title, such as a badge or a count. */
  aside?: ReactNode;
  /** One sentence under the title. */
  description?: ReactNode;
  className?: string;
  children: ReactNode;
}

/** Card surface used by every lab area, matching the Learn page's cards. */
export function Panel({ title, headingId, aside, description, className = "", children }: PanelProps) {
  return (
    <section
      aria-labelledby={headingId}
      className={`flex min-w-0 flex-col gap-4 rounded-2xl bg-surface p-5 sm:p-6 ${className}`}
    >
      <div className="flex flex-col gap-1">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 id={headingId} className="scroll-mt-24 text-base font-semibold text-fg">
            {title}
          </h3>
          {aside}
        </div>
        {description && <p className="text-sm leading-6 text-muted">{description}</p>}
      </div>
      {children}
    </section>
  );
}

/** Small neutral label, e.g. "Educational vocabulary" or "Illustrative scores". */
export function Badge({ children }: { children: ReactNode }) {
  return <span className="rounded-md border border-line px-2 py-0.5 text-xs text-muted">{children}</span>;
}
