import { LearnPage, learnMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("multi-head-attention");

export const metadata = learnMetadata(learningModule);

/** /learn/multi-head-attention */
export default function MultiHeadAttentionLearnPage() {
  return <LearnPage learningModule={learningModule} />;
}
