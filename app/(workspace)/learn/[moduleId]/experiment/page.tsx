import type { ComponentType } from "react";
import type { Metadata } from "next";
import { EmbeddingsExperiment } from "@/components/experiments/embeddings/EmbeddingsExperiment";
import { TokenizationExperiment } from "@/components/experiments/tokenization/TokenizationExperiment";
import { Callout } from "@/components/learn/lesson/Callout";
import { SectionComingSoon } from "@/components/learn/SectionComingSoon";
import { getExperience, getExperienceStatus } from "@/content/module-registry";
import type { ModuleId } from "@/content/modules";
import { resolveModule } from "../resolve-module";

/**
 * The Experiment experience of each module that has one. Whether learners see it is decided by
 * content/modules.ts (availability.experiment); this map only says which component renders it.
 */
const COMPONENTS: Partial<Record<ModuleId, ComponentType>> = {
  tokenization: TokenizationExperiment,
  embeddings: EmbeddingsExperiment,
};

/** Unpublished experiences can be reviewed under `next dev`; production builds never show them. */
const DEVELOPMENT_PREVIEW = process.env.NODE_ENV === "development";

export async function generateMetadata({
  params,
}: PageProps<"/learn/[moduleId]/experiment">): Promise<Metadata> {
  const { title } = resolveModule((await params).moduleId);
  return { title: `Experiment · ${title}`, description: `${title}: ${getExperience("experiment").purpose}` };
}

/** /learn/<id>/experiment */
export default async function ModuleExperimentPage({ params }: PageProps<"/learn/[moduleId]/experiment">) {
  const learningModule = resolveModule((await params).moduleId);
  const Component = COMPONENTS[learningModule.id];

  if (Component && getExperienceStatus(learningModule.id, "experiment") === "available") return <Component />;

  if (Component && DEVELOPMENT_PREVIEW) {
    return (
      <div className="flex flex-col gap-6">
        <Callout
          tone="caution"
          title="Development preview"
          text="This Experiment is not published. Production builds show “coming soon” here until availability.experiment is enabled in content/modules.ts."
        />
        <Component />
      </div>
    );
  }

  return (
    <SectionComingSoon heading="Experiment">
      {`${getExperience("experiment").upcoming} arrives for ${learningModule.title} in a later milestone.`}
    </SectionComingSoon>
  );
}
