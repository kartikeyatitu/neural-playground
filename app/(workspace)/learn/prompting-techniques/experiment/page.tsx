import { PromptingTechniquesExperiment } from "@/components/experiments/prompting-techniques/PromptingTechniquesExperiment";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("prompting-techniques");

export const metadata = experienceMetadata(learningModule, "experiment");

/** /learn/prompting-techniques/experiment */
export default function PromptingTechniquesExperimentPage() {
  return <ExperiencePage learningModule={learningModule} experience="experiment" Component={PromptingTechniquesExperiment} />;
}
