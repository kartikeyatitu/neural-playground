import { LearnPage, learnMetadata } from "@/components/learn/module-route/ModulePages";
import { requireModule } from "@/content/module-registry";

const learningModule = requireModule("messages-and-roles");

export const metadata = learnMetadata(learningModule);

/** /learn/messages-and-roles */
export default function MessagesAndRolesLearnPage() {
  return <LearnPage learningModule={learningModule} />;
}
