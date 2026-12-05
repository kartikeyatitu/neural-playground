import { Brand } from "@/components/layout/Brand";
import { Header } from "@/components/layout/Header";
import { Sidebar } from "@/components/layout/Sidebar";
import { WorkspaceShell } from "@/components/layout/WorkspaceShell";

/**
 * Shared workspace interface for every route in the (workspace) group.
 * The group name is not part of the URL, so app/(workspace)/page.tsx serves "/".
 */
export default function WorkspaceLayout({ children }: LayoutProps<"/">) {
  return (
    <WorkspaceShell brand={<Brand />} sidebar={<Sidebar />} header={<Header />}>
      {children}
    </WorkspaceShell>
  );
}
