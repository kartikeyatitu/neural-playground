import { ActiveTableOfContents } from "./ActiveTableOfContents";
import { TocLinks, type TocItem } from "./toc-links";

export type { TocItem } from "./toc-links";

interface TableOfContentsProps {
  items: readonly TocItem[];
  /** "disclosure": collapsible, shown below xl. "sidebar": sticky column, shown at xl and up. */
  variant: "disclosure" | "sidebar";
}

/**
 * In-page navigation with plain #anchor links.
 * - "disclosure" (below xl): a native <details>, server-rendered, no client JavaScript.
 * - "sidebar" (xl and up): sticky column that highlights the section being read (client).
 */
export function TableOfContents({ items, variant }: TableOfContentsProps) {
  if (variant === "sidebar") return <ActiveTableOfContents items={items} />;

  return (
    <details className="group rounded-2xl bg-surface xl:hidden">
      <summary className="flex cursor-pointer list-none items-center justify-between rounded-2xl px-4 py-3 text-sm font-medium text-fg focus-visible:outline-2 focus-visible:outline-accent [&::-webkit-details-marker]:hidden">
        On this page
        <span aria-hidden="true" className="text-muted transition-transform group-open:rotate-180">
          ▾
        </span>
      </summary>
      <nav aria-label="On this page" className="px-2 pb-3">
        <TocLinks items={items} />
      </nav>
    </details>
  );
}
