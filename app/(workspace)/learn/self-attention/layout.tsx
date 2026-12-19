import { ModuleShell } from "@/components/learn/module-route/ModuleShell";
import { requireModule } from "@/content/module-registry";

/** /learn/self-attention/*: a dedicated route folder, so its pages bundle only this module's labs (see dedicated-routes.ts). */
export default function SelfAttentionLayout({ children }: LayoutProps<"/learn/self-attention">) {
  return <ModuleShell learningModule={requireModule("self-attention")}>{children}</ModuleShell>;
}
