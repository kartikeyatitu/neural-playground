import { learningModules } from "@/content/modules";
import { NavLink } from "./NavLink";
import { workspaceNav } from "./workspace-nav";

function SectionLabel({ children }: { children: string }) {
  return (
    <h2 className="px-3 text-xs font-medium tracking-wider text-muted uppercase">
      {children}
    </h2>
  );
}

/**
 * Sidebar content: workspace sections and the learning path.
 * Rendered once on the server and placed by WorkspaceShell in both the desktop
 * column and the mobile drawer. Only routes that exist are links; upcoming items
 * are dimmed plain text with a screen-reader-only status.
 */
export function Sidebar() {
  return (
    <div className="flex h-full flex-col gap-6 overflow-y-auto px-4 py-6">
      <nav aria-label="Workspace" className="flex flex-col gap-3">
        <SectionLabel>Workspace</SectionLabel>
        <ul className="flex flex-col gap-1">
          {workspaceNav.map((item) => {
            const Icon = item.icon;
            return (
              <li key={item.label}>
                {item.status === "available" ? (
                  <NavLink href={item.href} icon={<Icon className="size-5 shrink-0" />}>
                    {item.label}
                  </NavLink>
                ) : (
                  <span className="flex items-center gap-3 px-3 py-2.5 text-base text-muted/70">
                    <Icon className="size-5 shrink-0" />
                    {item.label}
                    <span className="sr-only"> (coming soon)</span>
                  </span>
                )}
              </li>
            );
          })}
        </ul>
      </nav>

      <hr className="mx-3 border-line" />

      <nav aria-label="Your learning" className="flex flex-col gap-3">
        <SectionLabel>Your learning</SectionLabel>
        <ol className="flex flex-col gap-1">
          {learningModules.map((module) => (
            <li key={module.id} className="flex gap-2 px-3 py-1.5 text-base text-muted/80">
              <span className="shrink-0 font-mono text-sm leading-6 text-muted">
                {String(module.order).padStart(2, "0")}
              </span>
              <span>
                {module.title}
                {module.status === "upcoming" && <span className="sr-only"> (upcoming)</span>}
              </span>
            </li>
          ))}
        </ol>
      </nav>
    </div>
  );
}
