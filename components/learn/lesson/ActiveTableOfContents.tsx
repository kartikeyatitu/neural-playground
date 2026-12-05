"use client";

import { TocLinks, type TocItem } from "./toc-links";
import { useActiveSection } from "./use-active-section";

/**
 * Desktop (xl+) sticky table of contents that highlights the section being read.
 * A Client Component because it observes the page; it receives the items as plain data.
 */
export function ActiveTableOfContents({ items }: { items: readonly TocItem[] }) {
  const activeId = useActiveSection(items.map((item) => item.id));

  return (
    <nav aria-label="On this page" className="sticky top-24 hidden xl:block">
      <p className="px-2 pb-2 text-xs font-medium tracking-wider text-muted uppercase">On this page</p>
      <TocLinks items={items} activeId={activeId} />
    </nav>
  );
}
