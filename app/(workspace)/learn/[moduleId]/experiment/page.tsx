import type { ComponentType } from "react";
import type { Metadata } from "next";
import { TokenizationExperiment } from "@/components/experiments/tokenization/TokenizationExperiment";
import { SectionComingSoon } from "@/components/learn/SectionComingSoon";
import { getExperience, getExperienceStatus } from "@/content/module-registry";
import type { ModuleId } from "@/content/modules";
import { resolveModule } from "../resolve-module";

/**
 * The Experiment experience of each module that has one. Whether it is shown is decided by
 * content/modules.ts (availability.experiment); this map only says which component renders it.
 */
const TokenizationExperimentONENTS: Partial<Record<ModuleId, ComponentType>> = {
  tokenization: TokenizationExperiment,
};

export async function generateMetadata({
  params,
}: PageProps<"/learn/[moduleId]/experiment">): Promise<Metadata> {
  const { title } = resolveModule((await params).moduleId);
  return { title: `Experiment · ${title}`, description: `${title}: ${getExperience("experiment").purpose}` };
}

/** /learn/<id>/experiment */
export default async function ModuleExperimentPage({ params }: PageProps<"/learn/[moduleId]/experiment">) {
  const learningModule = resolveModule((await params).moduleId);
  const Component = TokenizationExperimentONENTS[learningModule.id];

  if (Component && getExperienceStatus(learningModule.id, "experiment") === "available") return <Component />;

  return (
    <SectionComingSoon heading="Experiment">
      {`${getExperience("experiment").upcoming} arrives for ${learningModule.title} in a later milestone.`}
    </SectionComingSoon>
  );
}
