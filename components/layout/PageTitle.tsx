"use client";

import { usePathname } from "next/navigation";
import { getWorkspacePageTitle } from "./workspace-nav";

/**
 * Current page title for the shared header. Layouts can't read the URL on the server,
 * so the title is derived from the pathname here.
 */
export function PageTitle() {
  const title = getWorkspacePageTitle(usePathname());

  return (
    <nav aria-label="Breadcrumb" className="min-w-0">
      <ol className="flex items-center text-sm">
        <li aria-current="page" className="truncate font-medium text-muted">
          {title}
        </li>
      </ol>
    </nav>
  );
}
