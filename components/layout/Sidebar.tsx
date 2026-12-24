import { ChevronRightIcon } from "@/components/ui/icons";
import { getCurriculumGroups, moduleHref } from "@/content/module-registry";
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
 * column and the mobile drawer. Only routes that exist are links; upcoming workspace
 * sections and upcoming curriculum topics are dimmed plain text with a screen-reader-only status.
 * The learning path is grouped by curriculum group (content/modules.ts).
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
                  <NavLink
                    href={item.href}
                    match={item.match}
                    icon={<Icon className="size-5 shrink-0" />}
                  >
                    {item.label}
                  </NavLink>
                ) : (
                  <span className="flex items-center gap-3 px-3 py-2.5 text-base text-muted/70">
                    <Icon className="size-5 shrink-0" />
                    {item.label}
                    <span className="sr-only"> (overview of all modules coming soon)</span>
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
        <ul className="flex flex-col gap-1">
          {getCurriculumGroups().map((group) => (
            <li key={group.id}>
              {/* Native disclosure: keyboard and screen-reader support without client JavaScript. Groups with built modules start open, so the current module is visible. */}
              <details open={group.status === "available"} className="group/curriculum">
                <summary className="flex cursor-pointer list-none items-center gap-2 rounded-lg px-3 py-1.5 text-sm font-medium text-fg hover:bg-surface focus-visible:outline-2 focus-visible:outline-accent [&::-webkit-details-marker]:hidden">
                  <ChevronRightIcon className="size-4 shrink-0 text-muted transition-transform group-open/curriculum:rotate-90 motion-reduce:transition-none" />
                  <span className="min-w-0 flex-1">{group.title}</span>
                  <span className="shrink-0 font-mono text-xs font-normal text-muted">
                    {group.status === "available" ? (
                      <>
                        {group.modules.length}/{group.total}
                        <span className="sr-only"> modules available</span>
                      </>
                    ) : (
                      "Upcoming"
                    )}
                  </span>
                </summary>
                {group.workspaces.length > 0 && (
                  <ul className="mt-1 flex flex-col gap-1 pl-3" aria-label={`${group.title} workspaces`}>
                    {group.workspaces.map((workspace) => (
                      <li key={workspace.href}>
                        {/* Unnumbered: a shared workspace, not a module. Not prefetched: this link is on every page. */}
                        <NavLink href={workspace.href} match="prefix" variant="compact" prefetch={false}>
                          <span>{workspace.title}</span>
                        </NavLink>
                      </li>
                    ))}
                  </ul>
                )}
                <ol className="mt-1 flex flex-col gap-1 pl-3">
                  {group.modules.map((module) => (
                    <li key={module.id}>
                      <NavLink href={moduleHref(module.id)} match="prefix" variant="compact">
                        <span className="shrink-0 font-mono text-sm leading-6 text-muted">{String(module.groupOrder).padStart(2, "0")}</span>
                        <span>{module.title}</span>
                      </NavLink>
                    </li>
                  ))}
                  {group.status === "available" && group.upcoming.length > 0 && (
                    <li className="px-3 py-1 text-xs text-muted/80">{group.upcoming.length} more topics upcoming</li>
                  )}
                  {group.status === "upcoming" &&
                    group.upcoming.map((topic) => (
                      <li key={topic} className="px-3 py-1 text-sm text-muted/70">
                        {topic}
                        <span className="sr-only"> (upcoming)</span>
                      </li>
                    ))}
                </ol>
              </details>
            </li>
          ))}
        </ul>
      </nav>
    </div>
  );
}
