import { InferenceImplementLab } from "@/components/implement/llm-inference/InferenceImplementLab";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("llm-inference");

export const metadata = experienceMetadata(learningModule, "implement");

/** /learn/llm-inference/implement */
export default function LlmInferenceImplementPage() {
  return <ExperiencePage learningModule={learningModule} experience="implement" Component={InferenceImplementLab} />;
}
