import { ModuleShell } from "@/components/learn/module-route/ModuleShell";
import { requireModule } from "@/content/module-registry";

/** /learn/prompt-fundamentals/*: a dedicated route folder, so its pages bundle only this module's labs (see dedicated-routes.ts). */
export default function PromptFundamentalsLayout({ children }: LayoutProps<"/learn/prompt-fundamentals">) {
  return <ModuleShell learningModule={requireModule("prompt-fundamentals")}>{children}</ModuleShell>;
}
