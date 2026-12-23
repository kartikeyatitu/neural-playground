import { LearnPage, learnMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("prompting-techniques");

export const metadata = learnMetadata(learningModule);

/** /learn/prompting-techniques */
export default function PromptingTechniquesLearnPage() {
  return <LearnPage learningModule={learningModule} />;
}
