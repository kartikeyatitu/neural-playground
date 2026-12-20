import { MultiHeadExperiment } from "@/components/experiments/multi-head-attention/MultiHeadExperiment";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("multi-head-attention");

export const metadata = experienceMetadata(learningModule, "experiment");

/** /learn/multi-head-attention/experiment */
export default function MultiHeadAttentionExperimentPage() {
  return <ExperiencePage learningModule={learningModule} experience="experiment" Component={MultiHeadExperiment} />;
}
