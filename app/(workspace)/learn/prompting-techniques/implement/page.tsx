import { PromptingTechniquesImplementLab } from "@/components/implement/prompting-techniques/PromptingTechniquesImplementLab";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("prompting-techniques");

export const metadata = experienceMetadata(learningModule, "implement");

/** /learn/prompting-techniques/implement */
export default function PromptingTechniquesImplementPage() {
  return <ExperiencePage learningModule={learningModule} experience="implement" Component={PromptingTechniquesImplementLab} />;
}
