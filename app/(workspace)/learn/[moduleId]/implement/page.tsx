import type { ComponentType } from "react";
import type { Metadata } from "next";
import { EmbeddingsImplementLab } from "@/components/implement/embeddings/EmbeddingsImplementLab";
import { ImplementationLab } from "@/components/implement/tokenization/ImplementationLab";
import { Callout } from "@/components/learn/lesson/Callout";
import { SectionComingSoon } from "@/components/learn/SectionComingSoon";
import { getExperience, getExperienceStatus } from "@/content/module-registry";
import type { ModuleId } from "@/content/modules";
import { resolveModule } from "../resolve-module";

/**
 * The Implement experience of each module that has one. Whether learners see it is decided by
 * content/modules.ts (availability.implement); this map only says which component renders it.
 */
const COMPONENTS: Partial<Record<ModuleId, ComponentType>> = {
  tokenization: ImplementationLab,
  embeddings: EmbeddingsImplementLab,
};

/** Unpublished experiences can be reviewed under `next dev`; production builds never show them. */
const DEVELOPMENT_PREVIEW = process.env.NODE_ENV === "development";

export async function generateMetadata({
  params,
}: PageProps<"/learn/[moduleId]/implement">): Promise<Metadata> {
  const { title } = resolveModule((await params).moduleId);
  return { title: `Implement · ${title}`, description: `${title}: ${getExperience("implement").purpose}` };
}

/** /learn/<id>/implement */
export default async function ModuleImplementPage({ params }: PageProps<"/learn/[moduleId]/implement">) {
  const learningModule = resolveModule((await params).moduleId);
  const Component = COMPONENTS[learningModule.id];

  if (Component && getExperienceStatus(learningModule.id, "implement") === "available") return <Component />;

  if (Component && DEVELOPMENT_PREVIEW) {
    return (
      <div className="flex flex-col gap-6">
        <Callout
          tone="caution"
          title="Development preview"
          text="This Implement experience is not published. Production builds show “coming soon” here until availability.implement is enabled in content/modules.ts."
        />
        <Component />
      </div>
    );
  }

  return (
    <SectionComingSoon heading="Implement">
      {`${getExperience("implement").upcoming} arrives for ${learningModule.title} in a later milestone.`}
    </SectionComingSoon>
  );
}
