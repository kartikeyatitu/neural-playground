export interface TocItem {
  id: string;
  label: string;
  number?: string;
  /** Chapter title; consecutive items with the same chapter are listed under it. */
  chapter?: string;
}

type TocEntry = { kind: "item"; item: TocItem } | { kind: "chapter"; title: string; items: TocItem[] };

/** Consecutive items that share a chapter, grouped; items without a chapter stay on their own. */
function groupByChapter(items: readonly TocItem[]): TocEntry[] {
  const entries: TocEntry[] = [];
  for (const item of items) {
    const last = entries[entries.length - 1];
    if (item.chapter === undefined) entries.push({ kind: "item", item });
    else if (last?.kind === "chapter" && last.title === item.chapter) last.items.push(item);
    else entries.push({ kind: "chapter", title: item.chapter, items: [item] });
  }
  return entries;
}

interface TocLinksProps {
  items: readonly TocItem[];
  /** Section currently being read; highlighted with the accent and `aria-current`. */
  activeId?: string | null;
}

/**
 * The list of #anchor links. Shared by the server-rendered mobile disclosure and the
 * client-rendered desktop sidebar, so both look identical apart from the active state.
 */
export function TocLinks({ items, activeId = null }: TocLinksProps) {
  const link = (item: TocItem) => {
    const isActive = item.id === activeId;
    return (
      <li key={item.id}>
        <a
          href={`#${item.id}`}
          aria-current={isActive ? "location" : undefined}
          className={`flex gap-2 rounded-md px-2 py-1.5 text-sm focus-visible:outline-2 focus-visible:outline-accent ${
            isActive ? "bg-surface text-fg" : "text-muted hover:bg-surface hover:text-fg"
          }`}
        >
          <span
            aria-hidden="true"
            className={`w-5 shrink-0 font-mono text-xs leading-5 ${isActive ? "text-blue-300" : "text-muted"}`}
          >
            {item.number ?? ""}
          </span>
          <span>{item.label}</span>
        </a>
      </li>
    );
  };

  return (
    <ol className="flex flex-col gap-1">
      {groupByChapter(items).map((entry) =>
        entry.kind === "item" ? (
          link(entry.item)
        ) : (
          <li key={`chapter-${entry.title}`} className="flex flex-col gap-1 pt-2">
            <p className="px-2 text-xs font-medium tracking-wide text-fg">{entry.title}</p>
            <ol className="flex flex-col gap-1">{entry.items.map(link)}</ol>
          </li>
        ),
      )}
    </ol>
  );
}
