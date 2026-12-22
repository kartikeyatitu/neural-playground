import { MessagesAndRolesExperiment } from "@/components/experiments/messages-and-roles/MessagesAndRolesExperiment";
import { ExperiencePage, experienceMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("messages-and-roles");

export const metadata = experienceMetadata(learningModule, "experiment");

/** /learn/messages-and-roles/experiment */
export default function MessagesAndRolesExperimentPage() {
  return <ExperiencePage learningModule={learningModule} experience="experiment" Component={MessagesAndRolesExperiment} />;
}
