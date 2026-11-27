import type { ComponentType } from "react";
import {
  BookIcon,
  CodeIcon,
  DashboardIcon,
  FlaskIcon,
  type IconProps,
} from "@/components/ui/icons";

/**
 * Top-level workspace sections.
 * An item only gets an `href` once its route exists; until then it renders as "Soon".
 */
export type WorkspaceNavItem =
  | { label: string; icon: ComponentType<IconProps>; status: "available"; href: string }
  | { label: string; icon: ComponentType<IconProps>; status: "upcoming" };

export const workspaceNav: readonly WorkspaceNavItem[] = [
  { label: "Dashboard", icon: DashboardIcon, status: "available", href: "/" },
  { label: "Learn", icon: BookIcon, status: "upcoming" },
  { label: "Experiments", icon: FlaskIcon, status: "upcoming" },
  { label: "Implement", icon: CodeIcon, status: "upcoming" },
];

/** Title of the workspace section that owns `pathname`, used by the header. */
export function getWorkspacePageTitle(pathname: string): string {
  const match = workspaceNav.find(
    (item) => item.status === "available" && item.href === pathname,
  );
  return match?.label ?? "Workspace";
}
