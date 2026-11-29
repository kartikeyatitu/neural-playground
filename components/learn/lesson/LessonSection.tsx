import type { ReactNode } from "react";

interface LessonSectionProps {
  id: string;
  title: string;
  /** Position shown before the title, e.g. "01". Omitted for framing sections. */
  number?: string;
  children: ReactNode;
}

/**
 * An anchored lesson section. `scroll-mt-24` keeps the heading clear of the sticky
 * 64px header when jumping to #id (the docs' recommended fix for sticky headers).
 */
export function LessonSection({ id, title, number, children }: LessonSectionProps) {
  const headingId = `${id}-heading`;
  return (
    <section id={id} aria-labelledby={headingId} className="flex scroll-mt-24 flex-col gap-5">
      <h2 id={headingId} className="flex items-baseline gap-3 text-xl font-semibold tracking-tight text-fg sm:text-2xl">
        {number && (
          <span aria-hidden="true" className="font-mono text-sm font-normal text-blue-300">
            {number}
          </span>
        )}
        {title}
      </h2>
      {children}
    </section>
  );
}
