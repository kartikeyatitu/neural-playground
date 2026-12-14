import { ModuleShell } from "@/components/learn/module-route/ModuleShell";
import { requireModule } from "@/content/module-registry";

/** /learn/tokenization/*: a dedicated route folder, so its pages bundle only this module's labs (see dedicated-routes.ts). */
export default function TokenizationLayout({ children }: LayoutProps<"/learn/tokenization">) {
  return <ModuleShell learningModule={requireModule("tokenization")}>{children}</ModuleShell>;
}
