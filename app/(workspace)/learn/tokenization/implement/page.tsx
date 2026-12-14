import { ImplementationLab } from "@/components/implement/tokenization/ImplementationLab";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("tokenization");

export const metadata = experienceMetadata(learningModule, "implement");

/** /learn/tokenization/implement */
export default function TokenizationImplementPage() {
  return <ExperiencePage learningModule={learningModule} experience="implement" Component={ImplementationLab} />;
}
