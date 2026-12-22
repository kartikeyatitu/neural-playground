import { LearnPage, learnMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("prompt-fundamentals");

export const metadata = learnMetadata(learningModule);

/** /learn/prompt-fundamentals */
export default function PromptFundamentalsLearnPage() {
  return <LearnPage learningModule={learningModule} />;
}
