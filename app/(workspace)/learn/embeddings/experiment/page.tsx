import { EmbeddingsExperiment } from "@/components/experiments/embeddings/EmbeddingsExperiment";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("embeddings");

export const metadata = experienceMetadata(learningModule, "experiment");

/** /learn/embeddings/experiment */
export default function EmbeddingsExperimentPage() {
  return <ExperiencePage learningModule={learningModule} experience="experiment" Component={EmbeddingsExperiment} />;
}
