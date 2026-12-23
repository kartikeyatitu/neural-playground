import { ModuleShell } from "@/components/learn/module-route/ModuleShell";
import { requireModule } from "@/content/module-registry";

/** /learn/prompting-techniques/*: a dedicated route folder, so its pages bundle only this module's labs (see dedicated-routes.ts). */
export default function PromptingTechniquesLayout({ children }: LayoutProps<"/learn/prompting-techniques">) {
  return <ModuleShell learningModule={requireModule("prompting-techniques")}>{children}</ModuleShell>;
}
