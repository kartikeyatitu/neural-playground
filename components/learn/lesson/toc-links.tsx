export interface TocItem {
  id: string;
  label: string;
  number?: string;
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
  return (
    <ol className="flex flex-col gap-1">
      {items.map((item) => {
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
      })}
    </ol>
  );
}
