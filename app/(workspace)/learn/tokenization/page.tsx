import { LearnPage, learnMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("tokenization");

export const metadata = learnMetadata(learningModule);

/** /learn/tokenization */
export default function TokenizationLearnPage() {
  return <LearnPage learningModule={learningModule} />;
}
