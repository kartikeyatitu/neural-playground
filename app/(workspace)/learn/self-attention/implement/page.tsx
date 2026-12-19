import { SelfAttentionImplementLab } from "@/components/implement/self-attention/SelfAttentionImplementLab";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("self-attention");

export const metadata = experienceMetadata(learningModule, "implement");

/** /learn/self-attention/implement */
export default function SelfAttentionImplementPage() {
  return <ExperiencePage learningModule={learningModule} experience="implement" Component={SelfAttentionImplementLab} />;
}
