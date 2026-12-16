import { PositionalImplementLab } from "@/components/implement/positional-encoding/PositionalImplementLab";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("positional-encoding");

export const metadata = experienceMetadata(learningModule, "implement");

/** /learn/positional-encoding/implement */
export default function PositionalEncodingImplementPage() {
  return <ExperiencePage learningModule={learningModule} experience="implement" Component={PositionalImplementLab} />;
}
