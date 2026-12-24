import Link from "next/link";
import type { ReactNode } from "react";

interface ModuleCardProps {
  title: string;
  description: string;
  /** Module overview URL. When set, the whole card is clickable. */
  href?: string;
  /** Small label above the title, e.g. "Module 01". */
  eyebrow?: string;
  /** Decorative glyph, already coloured by the caller. */
  icon?: ReactNode;
  /** Set false for links to heavy routes (such as the Prompt Studio) so they are not prefetched. */
  prefetch?: false;
}

/**
 * Summary card for one learning module.
 * With `href`, it uses the "stretched link" pattern: the link wraps only the title
 * (so its accessible name is short), and a pseudo-element extends its click area
 * over the whole card.
 */
export function ModuleCard({ title, description, href, eyebrow, icon, prefetch }: ModuleCardProps) {
  return (
    <article
      className={`relative flex w-full flex-col gap-3 rounded-2xl bg-surface p-5 ${
        href
          ? "ring-1 ring-transparent hover:ring-line has-[a:focus-visible]:outline-2 has-[a:focus-visible]:outline-accent"
          : ""
      }`}
    >
      {icon && (
        <span aria-hidden="true" className="flex size-6 items-center justify-center">
          {icon}
        </span>
      )}
      {eyebrow && <span className="font-mono text-xs text-muted">{eyebrow}</span>}
      <div className="flex flex-col gap-1">
        <h3 className="text-lg leading-snug font-semibold text-fg">
          {href ? (
            <Link href={href} {...(prefetch === false ? { prefetch: false } : {})} className="after:absolute after:inset-0 focus-visible:outline-none">
              {title}
            </Link>
          ) : (
            title
          )}
        </h3>
        <p className="text-sm text-muted">{description}</p>
      </div>
    </article>
  );
}
