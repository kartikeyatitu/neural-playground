import type { ComponentType } from "react";
import type { Metadata } from "next";
import { LearningProgress } from "@/components/dashboard/LearningProgress";
import { ModuleCard } from "@/components/dashboard/ModuleCard";
import { WelcomeSection } from "@/components/dashboard/WelcomeSection";
import {
  BinaryIcon,
  BlocksIcon,
  BrainCircuitIcon,
  NodesIcon,
  type IconProps,
} from "@/components/ui/icons";
import { CurriculumOverview } from "@/components/dashboard/CurriculumOverview";
import { moduleHref } from "@/content/module-registry";
import { learningModules, type ModuleId } from "@/content/modules";

export const metadata: Metadata = {
  title: "Dashboard",
};

/** Glyph and colour for each highlighted module. The only non-accent colours in the UI. */
const featuredVisuals: Partial<
  Record<ModuleId, { icon: ComponentType<IconProps>; className: string }>
> = {
  tokenization: { icon: BinaryIcon, className: "text-blue-400" },
  embeddings: { icon: NodesIcon, className: "text-violet-400" },
  "self-attention": { icon: BrainCircuitIcon, className: "text-emerald-400" },
  "transformer-architectures": { icon: BlocksIcon, className: "text-amber-400" },
};

export default function DashboardPage() {
  const featuredModules = learningModules.filter((module) => module.featured);

  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-6 px-4 py-8 sm:px-6 sm:py-10 lg:px-10">
      <WelcomeSection />

      {/* No progress is tracked yet, so completed is honestly 0. */}
      <LearningProgress completed={0} total={learningModules.length} />

      <section aria-labelledby="modules-heading">
        <h2 id="modules-heading" className="sr-only">
          Highlighted modules
        </h2>
        {/* 1 column on mobile, 2 on tablet and small laptops, 4 on wide desktop. */}
        <ul className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {featuredModules.map((module) => {
            const visual = featuredVisuals[module.id];
            return (
              <li key={module.id} className="flex">
                <ModuleCard
                  title={module.title}
                  description={module.summary}
                  href={moduleHref(module.id)}
                  icon={visual ? <visual.icon className={`size-6 ${visual.className}`} /> : null}
                />
              </li>
            );
          })}
        </ul>
      </section>

      <CurriculumOverview />
    </div>
  );
}
