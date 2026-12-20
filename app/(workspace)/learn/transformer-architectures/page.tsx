import { LearnPage, learnMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("transformer-architectures");

export const metadata = learnMetadata(learningModule);

/** /learn/transformer-architectures */
export default function TransformerArchitecturesLearnPage() {
  return <LearnPage learningModule={learningModule} />;
}
