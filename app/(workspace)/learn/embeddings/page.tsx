import { LearnPage, learnMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("embeddings");

export const metadata = learnMetadata(learningModule);

/** /learn/embeddings */
export default function EmbeddingsLearnPage() {
  return <LearnPage learningModule={learningModule} />;
}
