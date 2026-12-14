import { EmbeddingsImplementLab } from "@/components/implement/embeddings/EmbeddingsImplementLab";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("embeddings");

export const metadata = experienceMetadata(learningModule, "implement");

/** /learn/embeddings/implement */
export default function EmbeddingsImplementPage() {
  return <ExperiencePage learningModule={learningModule} experience="implement" Component={EmbeddingsImplementLab} />;
}
