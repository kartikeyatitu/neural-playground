import { SelfAttentionExperiment } from "@/components/experiments/self-attention/SelfAttentionExperiment";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("self-attention");

export const metadata = experienceMetadata(learningModule, "experiment");

/** /learn/self-attention/experiment */
export default function SelfAttentionExperimentPage() {
  return <ExperiencePage learningModule={learningModule} experience="experiment" Component={SelfAttentionExperiment} />;
}
