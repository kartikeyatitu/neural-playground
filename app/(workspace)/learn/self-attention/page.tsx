import { LearnPage, learnMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("self-attention");

export const metadata = learnMetadata(learningModule);

/** /learn/self-attention */
export default function SelfAttentionLearnPage() {
  return <LearnPage learningModule={learningModule} />;
}
