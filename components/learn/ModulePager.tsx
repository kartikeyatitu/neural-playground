import Link from "next/link";
import type { AdjacentModules } from "@/content/module-registry";
import { moduleHref } from "@/content/module-registry";

/** Previous / next module links at the bottom of every module page. */
export function ModulePager({ previous, next }: AdjacentModules) {
  return (
    <nav aria-label="Previous and next module"className="grid grid-cols-1 gap-3 border-t border-line pt-6 sm:grid-cols-2">
      {previous ? (
        <Link
          href={moduleHref(previous.id)}
          className="flex flex-col gap-1 rounded-2xl bg-surface p-4 ring-1 ring-transparent hover:ring-line focus-visible:outline-2 focus-visible:outline-accent"
        >
          <span className="text-xs text-muted">← Previous module</span>
          <span className="font-medium text-fg">{previous.title}</span>
        </Link>
      ) : (
        <span aria-hidden="true" className="hidden sm:block" />
      )}
      {next && (
        <Link
          href={moduleHref(next.id)}
          className="flex flex-col gap-1 rounded-2xl bg-surface p-4 text-right ring-1 ring-transparent hover:ring-line focus-visible:outline-2 focus-visible:outline-accent"
        >
          <span className="text-xs text-muted">Next module →</span>
          <span className="font-medium text-fg">{next.title}</span>
        </Link>
      )}
    </nav>
  );
}
