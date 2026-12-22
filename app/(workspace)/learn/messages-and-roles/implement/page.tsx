import { MessagesAndRolesImplementLab } from "@/components/implement/messages-and-roles/MessagesAndRolesImplementLab";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("messages-and-roles");

export const metadata = experienceMetadata(learningModule, "implement");

/** /learn/messages-and-roles/implement */
export default function MessagesAndRolesImplementPage() {
  return <ExperiencePage learningModule={learningModule} experience="implement" Component={MessagesAndRolesImplementLab} />;
}
