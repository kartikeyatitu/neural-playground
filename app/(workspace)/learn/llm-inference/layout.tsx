import { ModuleShell } from "@/components/learn/module-route/ModuleShell";
import { requireModule } from "@/content/module-registry";

/** /learn/llm-inference/*: a dedicated route folder, so its pages bundle only this module's labs (see dedicated-routes.ts). */
export default function LlmInferenceLayout({ children }: LayoutProps<"/learn/llm-inference">) {
  return <ModuleShell learningModule={requireModule("llm-inference")}>{children}</ModuleShell>;
}
