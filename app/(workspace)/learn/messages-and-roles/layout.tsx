import { ModuleShell } from "@/components/learn/module-route/ModuleShell";
import { requireModule } from "@/content/module-registry";

/** /learn/messages-and-roles/*: a dedicated route folder, so its pages bundle only this module's labs (see dedicated-routes.ts). */
export default function MessagesAndRolesLayout({ children }: LayoutProps<"/learn/messages-and-roles">) {
  return <ModuleShell learningModule={requireModule("messages-and-roles")}>{children}</ModuleShell>;
}
