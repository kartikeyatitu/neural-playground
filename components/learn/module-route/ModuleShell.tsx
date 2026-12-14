import type { ReactNode } from "react";
import { ModuleHeader } from "@/components/learn/ModuleHeader";
import { ModulePager } from "@/components/learn/ModulePager";
import { ModuleExperienceTabs, type ExperienceTab } from "@/components/learn/ModuleExperienceTabs";
import { MODULE_EXPERIENCES, getAdjacentModules, getExperienceStatus, moduleHref } from "@/content/module-registry";
import { MODULE_IDS, type LearningModule } from "@/content/modules";

/**
 * The frame around every module page: header, Learn / Experiment / Implement tabs and the
 * previous / next pager. Used by the generic [moduleId] layout and by the dedicated layouts of
 * modules that have their own route folder (see dedicated-routes.ts).
 */
export function ModuleShell({ learningModule, children }: { learningModule: LearningModule; children: ReactNode }) {
  const tabs: ExperienceTab[] = MODULE_EXPERIENCES.map((experience) => ({
    href: moduleHref(learningModule.id, experience.id),
    label: experience.label,
    status: getExperienceStatus(learningModule.id, experience.id),
  }));

  return (
    <div className="mx-auto flex w-full max-w-5xl flex-col gap-8 px-4 py-8 sm:px-6 sm:py-10 lg:px-10">
      <div className="flex flex-col gap-6">
        <ModuleHeader module={learningModule} total={MODULE_IDS.length} />
        <ModuleExperienceTabs tabs={tabs} />
      </div>
      {children}
      <ModulePager {...getAdjacentModules(learningModule.id)} />
    </div>
  );
}
