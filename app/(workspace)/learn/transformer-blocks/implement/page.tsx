import { TransformerBlocksImplementLab } from "@/components/implement/transformer-blocks/TransformerBlocksImplementLab";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("transformer-blocks");

export const metadata = experienceMetadata(learningModule, "implement");

/** /learn/transformer-blocks/implement */
export default function TransformerBlocksImplementPage() {
  return <ExperiencePage learningModule={learningModule} experience="implement" Component={TransformerBlocksImplementLab} />;
}
