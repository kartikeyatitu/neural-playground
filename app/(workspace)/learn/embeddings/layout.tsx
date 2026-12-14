import { ModuleShell } from "@/components/learn/module-route/ModuleShell";
import { requireModule } from "@/content/module-registry";

/** /learn/embeddings/*: a dedicated route folder, so its pages bundle only this module's labs (see dedicated-routes.ts). */
export default function EmbeddingsLayout({ children }: LayoutProps<"/learn/embeddings">) {
  return <ModuleShell learningModule={requireModule("embeddings")}>{children}</ModuleShell>;
}
