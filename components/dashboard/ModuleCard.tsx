import type { ReactNode } from "react";
import type { ModuleStatus } from "@/content/modules";

interface ModuleCardProps {
  title: string;
  description: string;
  status: ModuleStatus;
  /** Decorative glyph, already coloured by the caller. */
  icon: ReactNode;
}

/**
 * Summary card for one learning module. Not a link yet: module pages don't exist,
 * so the card is static and its status is announced to screen readers.
 */
export function ModuleCard({ title, description, status, icon }: ModuleCardProps) {
  return (
    <article className="flex w-full flex-col gap-3 rounded-2xl bg-surface p-5">
      <span aria-hidden="true" className="flex size-6 items-center justify-center">
        {icon}
      </span>
      <div className="flex flex-col gap-1">
        <h3 className="text-lg leading-snug font-semibold text-fg">
          {title}
          {status === "upcoming" && <span className="sr-only"> (coming soon)</span>}
        </h3>
        <p className="text-sm text-muted">{description}</p>
      </div>
    </article>
  );
}
