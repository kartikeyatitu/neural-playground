import { ModuleShell } from "@/components/learn/module-route/ModuleShell";
import { requireModule } from "@/content/module-registry";

/** /learn/multi-head-attention/*: a dedicated route folder, so its pages bundle only this module's labs (see dedicated-routes.ts). */
export default function MultiHeadAttentionLayout({ children }: LayoutProps<"/learn/multi-head-attention">) {
  return <ModuleShell learningModule={requireModule("multi-head-attention")}>{children}</ModuleShell>;
}
