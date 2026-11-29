"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

export interface ExperienceTab {
  href: string;
  label: string;
  /** Upcoming tabs still link to their route, which explains that it isn't available yet. */
  upcoming: boolean;
}

/**
 * Learn / Experiment / Implement navigation for a module.
 * A Client Component only because the active tab comes from usePathname();
 * the tab list itself is built on the server and passed in as plain data.
 */
export function ModuleExperienceTabs({ tabs }: { tabs: readonly ExperienceTab[] }) {
  const pathname = usePathname();

  return (
    <nav aria-label="Module experiences" className="border-b border-line">
      <ul className="-mb-px flex gap-1 overflow-x-auto">
        {tabs.map((tab) => {
          const isActive = pathname === tab.href;
          return (
            <li key={tab.href} className="shrink-0">
              <Link
                href={tab.href}
                aria-current={isActive ? "page" : undefined}
                className={`inline-flex items-center gap-2 border-b-2 px-3 py-2.5 text-sm font-medium focus-visible:rounded-t-lg focus-visible:outline-2 focus-visible:outline-accent ${
                  isActive
                    ? "border-accent text-fg"
                    : "border-transparent text-muted hover:border-line hover:text-fg"
                }`}
              >
                {tab.label}
                {tab.upcoming && (
                  <>
                    <span
                      aria-hidden="true"
                      className="rounded border border-line px-1.5 py-px text-[0.6875rem] leading-4 font-normal text-muted"
                    >
                      Soon
                    </span>
                    <span className="sr-only">, coming soon</span>
                  </>
                )}
              </Link>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
