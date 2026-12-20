import { LearnPage, learnMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("transformer-blocks");

export const metadata = learnMetadata(learningModule);

/** /learn/transformer-blocks */
export default function TransformerBlocksLearnPage() {
  return <LearnPage learningModule={learningModule} />;
}
