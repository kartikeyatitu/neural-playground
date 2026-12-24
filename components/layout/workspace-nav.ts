import type { ComponentType } from "react";
import {
  BookIcon,
  CodeIcon,
  DashboardIcon,
  FlaskIcon,
  type IconProps,
} from "@/components/ui/icons";
import { findWorkspace } from "@/content/workspaces";
import { isPathActive, type MatchMode } from "./active-path";

/**
 * Top-level workspace sections.
 * An item only gets an `href` once its route exists; until then it renders as upcoming.
 */
export type WorkspaceNavItem =
  | {
      label: string;
      icon: ComponentType<IconProps>;
      status: "available";
      href: string;
      match: MatchMode;
    }
  | { label: string; icon: ComponentType<IconProps>; status: "upcoming" };

export const workspaceNav: readonly WorkspaceNavItem[] = [
  { label: "Dashboard", icon: DashboardIcon, status: "available", href: "/", match: "exact" },
  { label: "Learn", icon: BookIcon, status: "available", href: "/learn", match: "prefix" },
  { label: "Experiments", icon: FlaskIcon, status: "upcoming" },
  { label: "Implement", icon: CodeIcon, status: "upcoming" },
];

/** Title of the workspace section that owns `pathname`, used by the header. */
export function getWorkspacePageTitle(pathname: string): string {
  const workspace = findWorkspace(pathname);
  if (workspace) return workspace.title;
  const match = workspaceNav.find(
    (item) => item.status === "available" && isPathActive(pathname, item.href, item.match),
  );
  return match?.label ?? "Workspace";
}
