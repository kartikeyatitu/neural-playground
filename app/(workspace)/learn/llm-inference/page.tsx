import { LearnPage, learnMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("llm-inference");

export const metadata = learnMetadata(learningModule);

/** /learn/llm-inference */
export default function LlmInferenceLearnPage() {
  return <LearnPage learningModule={learningModule} />;
}
