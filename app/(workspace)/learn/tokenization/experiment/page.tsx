import { TokenizationExperiment } from "@/components/experiments/tokenization/TokenizationExperiment";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("tokenization");

export const metadata = experienceMetadata(learningModule, "experiment");

/** /learn/tokenization/experiment */
export default function TokenizationExperimentPage() {
  return <ExperiencePage learningModule={learningModule} experience="experiment" Component={TokenizationExperiment} />;
}
