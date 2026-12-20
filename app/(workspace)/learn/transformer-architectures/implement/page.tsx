import { ArchitecturesImplementLab } from "@/components/implement/transformer-architectures/ArchitecturesImplementLab";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("transformer-architectures");

export const metadata = experienceMetadata(learningModule, "implement");

/** /learn/transformer-architectures/implement */
export default function TransformerArchitecturesImplementPage() {
  return <ExperiencePage learningModule={learningModule} experience="implement" Component={ArchitecturesImplementLab} />;
}
