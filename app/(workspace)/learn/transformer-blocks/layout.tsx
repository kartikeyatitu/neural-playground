import { ModuleShell } from "@/components/learn/module-route/ModuleShell";
import { requireModule } from "@/content/module-registry";

/** /learn/transformer-blocks/*: a dedicated route folder, so its pages bundle only this module's labs (see dedicated-routes.ts). */
export default function TransformerBlocksLayout({ children }: LayoutProps<"/learn/transformer-blocks">) {
  return <ModuleShell learningModule={requireModule("transformer-blocks")}>{children}</ModuleShell>;
}
