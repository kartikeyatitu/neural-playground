"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import { useWorkspaceDrawer } from "./WorkspaceShell";

interface NavLinkProps {
  href: string;
  icon: ReactNode;
  children: ReactNode;
}

/**
 * Sidebar link with an active state derived from the URL: accent icon and bold white text.
 * Closes the mobile drawer on click, so the drawer doesn't stay open across navigations
 * (the workspace layout, and its state, persist between pages).
 */
export function NavLink({ href, icon, children }: NavLinkProps) {
  const pathname = usePathname();
  const { close } = useWorkspaceDrawer();
  const isActive = pathname === href;

  return (
    <Link
      href={href}
      onClick={close}
      aria-current={isActive ? "page" : undefined}
      className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-base focus-visible:outline-2 focus-visible:outline-accent ${
        isActive
          ? "font-semibold text-fg [&>svg]:text-accent"
          : "text-muted hover:bg-surface hover:text-fg"
      }`}
    >
      {icon}
      {children}
    </Link>
  );
}
