import { ArchitecturesExperiment } from "@/components/experiments/transformer-architectures/ArchitecturesExperiment";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("transformer-architectures");

export const metadata = experienceMetadata(learningModule, "experiment");

/** /learn/transformer-architectures/experiment */
export default function TransformerArchitecturesExperimentPage() {
  return <ExperiencePage learningModule={learningModule} experience="experiment" Component={ArchitecturesExperiment} />;
}
