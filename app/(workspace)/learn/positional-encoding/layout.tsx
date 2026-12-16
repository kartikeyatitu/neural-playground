import { ModuleShell } from "@/components/learn/module-route/ModuleShell";
import { requireModule } from "@/content/module-registry";

/** /learn/positional-encoding/*: a dedicated route folder, so its pages bundle only this module's labs (see dedicated-routes.ts). */
export default function PositionalEncodingLayout({ children }: LayoutProps<"/learn/positional-encoding">) {
  return <ModuleShell learningModule={requireModule("positional-encoding")}>{children}</ModuleShell>;
}
