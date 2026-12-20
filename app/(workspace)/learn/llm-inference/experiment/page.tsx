import { InferenceExperiment } from "@/components/experiments/llm-inference/InferenceExperiment";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("llm-inference");

export const metadata = experienceMetadata(learningModule, "experiment");

/** /learn/llm-inference/experiment */
export default function LlmInferenceExperimentPage() {
  return <ExperiencePage learningModule={learningModule} experience="experiment" Component={InferenceExperiment} />;
}
