import { MultiHeadImplementLab } from "@/components/implement/multi-head-attention/MultiHeadImplementLab";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("multi-head-attention");

export const metadata = experienceMetadata(learningModule, "implement");

/** /learn/multi-head-attention/implement */
export default function MultiHeadAttentionImplementPage() {
  return <ExperiencePage learningModule={learningModule} experience="implement" Component={MultiHeadImplementLab} />;
}
