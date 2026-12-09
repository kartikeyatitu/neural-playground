import type { ComponentType } from "react";
import type { Metadata } from "next";
import { ImplementationLab } from "@/components/implement/tokenization/ImplementationLab";
import { SectionComingSoon } from "@/components/learn/SectionComingSoon";
import { getExperience, getExperienceStatus } from "@/content/module-registry";
import type { ModuleId } from "@/content/modules";
import { resolveModule } from "../resolve-module";

/**
 * The Implement experience of each module that has one. Whether it is shown is decided by
 * content/modules.ts (availability.implement); this map only says which component renders it.
 */
const ImplementationLabONENTS: Partial<Record<ModuleId, ComponentType>> = {
  tokenization: ImplementationLab,
};

export async function generateMetadata({
  params,
}: PageProps<"/learn/[moduleId]/implement">): Promise<Metadata> {
  const { title } = resolveModule((await params).moduleId);
  return { title: `Implement · ${title}`, description: `${title}: ${getExperience("implement").purpose}` };
}

/** /learn/<id>/implement */
export default async function ModuleImplementPage({ params }: PageProps<"/learn/[moduleId]/implement">) {
  const learningModule = resolveModule((await params).moduleId);
  const Component = ImplementationLabONENTS[learningModule.id];

  if (Component && getExperienceStatus(learningModule.id, "implement") === "available") return <Component />;

  return (
    <SectionComingSoon heading="Implement">
      {`${getExperience("implement").upcoming} arrives for ${learningModule.title} in a later milestone.`}
    </SectionComingSoon>
  );
}
