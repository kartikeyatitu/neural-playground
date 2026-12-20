import { TransformerBlocksExperiment } from "@/components/experiments/transformer-blocks/TransformerBlocksExperiment";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("transformer-blocks");

export const metadata = experienceMetadata(learningModule, "experiment");

/** /learn/transformer-blocks/experiment */
export default function TransformerBlocksExperimentPage() {
  return <ExperiencePage learningModule={learningModule} experience="experiment" Component={TransformerBlocksExperiment} />;
}
