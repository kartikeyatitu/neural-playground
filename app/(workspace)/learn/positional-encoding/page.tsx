import { LearnPage, learnMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("positional-encoding");

export const metadata = learnMetadata(learningModule);

/** /learn/positional-encoding */
export default function PositionalEncodingLearnPage() {
  return <LearnPage learningModule={learningModule} />;
}
