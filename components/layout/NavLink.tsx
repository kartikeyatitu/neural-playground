"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { isPathActive, type MatchMode } from "./active-path";
import { useWorkspaceDrawer } from "./WorkspaceShell";

interface NavLinkProps {
  href: string;
  children: ReactNode;
  icon?: ReactNode;
  /** Defaults to "exact". Use "prefix" for sections with nested routes. */
  match?: MatchMode;
  /** "primary" for workspace sections, "compact" for the learning-path list. */
  variant?: "primary" | "compact";
}

const VARIANT_STYLES = {
  primary: {
    base: "gap-3 px-3 py-2.5 text-base",
    active: "font-semibold text-fg [&>svg]:text-accent",
    idle: "text-muted hover:bg-surface hover:text-fg",
  },
  compact: {
    base: "gap-2 px-3 py-1.5 text-base",
    active: "bg-surface font-medium text-fg [&>span:first-child]:text-accent",
    idle: "text-muted hover:bg-surface hover:text-fg",
  },
} as const;

/**
 * Sidebar link with an active state derived from the URL.
 * Closes the mobile drawer on click, so the drawer doesn't stay open across navigations
 * (the workspace layout, and its state, persist between pages).
 */
export function NavLink({ href, children, icon, match = "exact", variant = "primary" }: NavLinkProps) {
  const pathname = usePathname();
  const { close } = useWorkspaceDrawer();
  const isActive = isPathActive(pathname, href, match);
  const styles = VARIANT_STYLES[variant];

  return (
    <Link
      href={href}
      onClick={close}
      aria-current={isActive ? "page" : undefined}
      className={`flex items-start rounded-lg focus-visible:outline-2 focus-visible:outline-accent ${styles.base} ${
        isActive ? styles.active : styles.idle
      }`}
    >
      {icon}
      {children}
    </Link>
  );
}
