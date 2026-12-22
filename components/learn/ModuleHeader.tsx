import { getCurriculumGroup } from "@/content/module-registry";
import type { LearningModule } from "@/content/modules";

interface ModuleHeaderProps {
  module: Pick<LearningModule, "group" | "groupOrder" | "title" | "summary">;
}

const pad = (n: number) => String(n).padStart(2, "0");

/**
 * Module title block shared by every section page. Holds the page's only <h1>. The number is the
 * module's position in its curriculum group, out of the group's planned size (built + upcoming).
 */
export function ModuleHeader({ module }: ModuleHeaderProps) {
  const group = getCurriculumGroup(module.group);
  return (
    <header className="flex flex-col gap-3">
      <p className="font-mono text-sm text-blue-300">
        {group.title} · Module {pad(module.groupOrder)}
        <span className="text-muted"> of {pad(group.total)}</span>
      </p>
      <h1 className="text-3xl font-semibold tracking-tight text-fg sm:text-4xl">{module.title}</h1>
      <p className="max-w-2xl text-base text-muted sm:text-lg">{module.summary}</p>
    </header>
  );
}
