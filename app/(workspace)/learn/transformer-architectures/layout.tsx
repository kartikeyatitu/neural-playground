import { ModuleShell } from "@/components/learn/module-route/ModuleShell";
import { requireModule } from "@/content/module-registry";

/** /learn/transformer-architectures/*: a dedicated route folder, so its pages bundle only this module's labs (see dedicated-routes.ts). */
export default function TransformerArchitecturesLayout({ children }: LayoutProps<"/learn/transformer-architectures">) {
  return <ModuleShell learningModule={requireModule("transformer-architectures")}>{children}</ModuleShell>;
}
