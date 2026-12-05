import { ModuleHeader } from "@/components/learn/ModuleHeader";
import { ModulePager } from "@/components/learn/ModulePager";
import { ModuleExperienceTabs, type ExperienceTab } from "@/components/learn/ModuleExperienceTabs";
import {
  MODULE_EXPERIENCES,
  getAdjacentModules,
  getExperienceStatus,
  moduleHref,
} from "@/content/module-registry";
import { MODULE_IDS } from "@/content/modules";
import { resolveModule } from "./resolve-module";

/**
 * Prerender all eight modules at build time. Child pages (learn, experiment,
 * implement) receive these params too, so every module route is static.
 * Cache Components requires at least one entry; we always return eight.
 */
export function generateStaticParams(): { moduleId: string }[] {
  return MODULE_IDS.map((moduleId) => ({ moduleId }));
}

/**
 * Every module route must be fully static. For an ID that isn't prerendered,
 * Next.js waits for the full render instead of streaming a shell first, so an
 * unknown ID reaches notFound() before any bytes are sent and returns a real 404.
 * (`dynamicParams = false` isn't available when Cache Components is enabled.)
 */
export const ensureStatic = "navigation";

export default async function ModuleLayout({ children, params }: LayoutProps<"/learn/[moduleId]">) {
  const { moduleId } = await params;
  const learningModule = resolveModule(moduleId);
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
