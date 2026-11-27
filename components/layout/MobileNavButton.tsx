"use client";

import { MenuIcon } from "@/components/ui/icons";
import { useWorkspaceDrawer } from "./WorkspaceShell";

/** Opens the navigation drawer. Hidden at lg+, where the sidebar is always visible. */
export function MobileNavButton() {
  const { isOpen, open } = useWorkspaceDrawer();

  return (
    <button
      type="button"
      onClick={open}
      aria-label="Open navigation"
      aria-controls="workspace-drawer"
      aria-expanded={isOpen}
      className="-ml-2 rounded-lg p-2 text-muted hover:bg-surface hover:text-fg focus-visible:outline-2 focus-visible:outline-accent lg:hidden"
    >
      <MenuIcon />
    </button>
  );
}
