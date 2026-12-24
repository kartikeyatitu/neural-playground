import type { Metadata } from "next";
import { ModuleCard } from "@/components/dashboard/ModuleCard";
import { CurriculumMap } from "@/components/learn/CurriculumMap";
import { UpcomingTopics } from "@/components/learn/UpcomingTopics";
import { getCurriculumGroups, moduleHref, moduleNumberLabel } from "@/content/module-registry";

export const metadata: Metadata = {
  title: "Learn",
  description: "The Neural Playground curriculum: LLM fundamentals, prompt engineering and the phases that follow.",
};

const pad = (n: number) => String(n).padStart(2, "0");

/** /learn: the curriculum, one section per group: its built modules as cards, then its upcoming topics. */
export default function LearnPage() {
  const groups = getCurriculumGroups();
  const built = groups.flatMap((group) => group.modules).length;

  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-10 px-4 py-8 sm:px-6 sm:py-10 lg:px-10">
      <header className="flex flex-col gap-3">
        <h1 className="text-3xl font-semibold tracking-tight text-fg sm:text-4xl">Learning path</h1>
        <p className="max-w-2xl text-base text-muted sm:text-lg">
          From how a language model works inside to engineering applications on top of one. {built} modules are available now; later phases are listed as
          upcoming.
        </p>
      </header>

      {groups.map((group) => (
        <section key={group.id} aria-labelledby={`group-${group.id}`} className="flex flex-col gap-4">
          <div className="flex flex-col gap-1">
            <p className="font-mono text-xs tracking-wide text-muted uppercase">
              Phase {pad(group.phase)} · {group.status === "available" ? `${group.modules.length} of ${group.total} available` : "Upcoming"}
            </p>
            <h2 id={`group-${group.id}`} className="text-xl font-semibold text-fg sm:text-2xl">
              {group.title}
            </h2>
            <p className="max-w-3xl text-sm text-muted sm:text-base">{group.summary}</p>
          </div>

          {group.workspaces.length > 0 && (
            <ul className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4" aria-label={`${group.title} workspaces`}>
              {group.workspaces.map((workspace) => (
                <li key={workspace.href} className="flex">
                  <ModuleCard eyebrow="Workspace" title={workspace.title} description={workspace.summary} href={workspace.href} prefetch={false} />
                </li>
              ))}
            </ul>
          )}

          {group.modules.length > 0 && (
            <ol className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              {group.modules.map((module) => (
                <li key={module.id} className="flex">
                  <ModuleCard eyebrow={moduleNumberLabel(module)} title={module.title} description={module.summary} href={moduleHref(module.id)} />
                </li>
              ))}
            </ol>
          )}

          <UpcomingTopics topics={group.upcoming} label={`Upcoming in ${group.title}`} />

          {group.id === "llm-fundamentals" && <CurriculumMap />}
        </section>
      ))}
    </div>
  );
}
