import { PositionalExperiment } from "@/components/experiments/positional-encoding/PositionalExperiment";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("positional-encoding");

export const metadata = experienceMetadata(learningModule, "experiment");

/** /learn/positional-encoding/experiment */
export default function PositionalEncodingExperimentPage() {
  return <ExperiencePage learningModule={learningModule} experience="experiment" Component={PositionalExperiment} />;
}
