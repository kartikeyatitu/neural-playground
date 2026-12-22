import { PromptFundamentalsImplementLab } from "@/components/implement/prompt-fundamentals/PromptFundamentalsImplementLab";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("prompt-fundamentals");

export const metadata = experienceMetadata(learningModule, "implement");

/** /learn/prompt-fundamentals/implement */
export default function PromptFundamentalsImplementPage() {
  return <ExperiencePage learningModule={learningModule} experience="implement" Component={PromptFundamentalsImplementLab} />;
}
