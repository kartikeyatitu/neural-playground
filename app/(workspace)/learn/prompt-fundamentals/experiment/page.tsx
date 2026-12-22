import { PromptFundamentalsExperiment } from "@/components/experiments/prompt-fundamentals/PromptFundamentalsExperiment";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("prompt-fundamentals");

export const metadata = experienceMetadata(learningModule, "experiment");

/** /learn/prompt-fundamentals/experiment */
export default function PromptFundamentalsExperimentPage() {
  return <ExperiencePage learningModule={learningModule} experience="experiment" Component={PromptFundamentalsExperiment} />;
}
